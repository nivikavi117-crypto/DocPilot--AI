import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import html
import io
import json
import math
import re
import urllib.parse
from collections import Counter

import requests
import streamlit as st

# -------------------- CONFIGURATION --------------------
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"

TEXT_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "llama-3.1-8b-instant",
]
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
HISTORY_LIMIT = 20

st.set_page_config(
    page_title="DocPilot AI",
    page_icon="ðŸ“š",
    layout="wide",
)

# -------------------- DESIGN --------------------
st.markdown(
    """
    <style>
    :root {
        --navy: #30205F;
        --periwinkle: #7556B8;
        --lavender: #C9B8E8;
        --cream: #F8F5FC;
    }
    .stApp { background: var(--cream); color: var(--navy); }
    section[data-testid="stSidebar"] {
        background: #F0EBF8;
        border-right: 1px solid var(--lavender);
    }
    #MainMenu, footer { visibility: hidden; }
    div[data-testid="stChatMessage"] {
        background: #FFFFFF;
        border: 1px solid var(--lavender);
        border-radius: 10px;
        padding: 1rem;
    }
    .stButton button, .stDownloadButton button {
        border-radius: 7px;
        background: var(--periwinkle);
        color: #FFFFFF;
        border: none;
    }
    .stButton button:hover, .stDownloadButton button:hover {
        background: var(--navy);
        color: #FFFFFF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------- SESSION STATE --------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "library" not in st.session_state:
    st.session_state.library = {}
if "image_results" not in st.session_state:
    st.session_state.image_results = []
if "image_notice" not in st.session_state:
    st.session_state.image_notice = ""


# -------------------- DOCUMENT PROCESSING --------------------
def read_file(name, raw):
    ext = name.rsplit(".", 1)[-1].lower()

    if ext == "pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        return [
            (f"page {i}", page.extract_text() or "")
            for i, page in enumerate(reader.pages, start=1)
        ]

    if ext == "docx":
        from docx import Document
        doc = Document(io.BytesIO(raw))
        paragraphs = [p.text for p in doc.paragraphs]
        table_rows = [
            " | ".join(cell.text for cell in row.cells)
            for table in doc.tables
            for row in table.rows
        ]
        return [("document", "\n".join(paragraphs + table_rows))]

    text = raw.decode("utf-8", errors="ignore")

    if ext == "ipynb":
        notebook = json.loads(text)
        result = []
        for i, cell in enumerate(notebook.get("cells", []), start=1):
            source = cell.get("source", "")
            if isinstance(source, list):
                source = "".join(source)
            result.append((f"cell {i}", source))
        return result

    return [("document", text)]


def split_text(text, size=900, overlap=150):
    text = re.sub(r"[ \t]+", " ", text).strip()
    start = 0

    while start < len(text):
        end = min(start + size, len(text))

        if end < len(text):
            for separator in ("\n", ". ", " "):
                cut = text.rfind(separator, start + size // 2, end)
                if cut != -1:
                    end = cut + len(separator)
                    break

        piece = text[start:end].strip()
        if piece:
            yield piece

        if end >= len(text):
            break

        start = max(0, end - overlap)


def index_file(uploaded_file):
    raw = uploaded_file.getvalue()
    file_hash = hashlib.sha256(raw).hexdigest()

    if file_hash in st.session_state.library:
        return

    sections = read_file(uploaded_file.name, raw)
    chunks = [
        {
            "source": uploaded_file.name,
            "where": location,
            "text": piece,
        }
        for location, section_text in sections
        for piece in split_text(section_text)
    ]

    if not chunks:
        raise ValueError("No readable text found in this file.")

    st.session_state.library[file_hash] = {
        "name": uploaded_file.name,
        "chunks": chunks,
    }


def get_documents():
    return list(st.session_state.library.values())


def retrieve(query, top_k=5):
    documents = get_documents()
    if not documents:
        return []

    chunks = [
        chunk
        for document in documents
        for chunk in document["chunks"]
    ]
    word_counts = [
        Counter(re.findall(r"\w+", chunk["text"].lower()))
        for chunk in chunks
    ]
    lengths = [sum(count.values()) for count in word_counts]
    average_length = sum(lengths) / max(len(lengths), 1)
    query_terms = set(re.findall(r"\w+", query.lower()))
    scores = []

    for index, counts in enumerate(word_counts):
        score = 0.0
        for term in query_terms:
            frequency = counts[term]
            document_frequency = sum(term in item for item in word_counts)
            if frequency and document_frequency:
                inverse_frequency = math.log(
                    1 + (len(chunks) - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
                length_factor = frequency + 1.5 * (
                    0.25 + 0.75 * lengths[index] / max(average_length, 1)
                )
                score += inverse_frequency * frequency * 2.5 / length_factor
        scores.append(score)

    best_indices = sorted(
        range(len(chunks)), key=lambda index: scores[index], reverse=True
    )[:top_k]
    return [
        {
            **chunks[index],
            "score": scores[index],
        }
        for index in best_indices
    ]


# -------------------- WEBPAGE READER --------------------
def fetch_webpage_text(url):
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20,
    )
    response.raise_for_status()

    clean_html = re.sub(
        r"<(script|style)[^>]*>.*?</\1>",
        " ",
        response.text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    clean_text = re.sub(r"<[^>]+>", " ", clean_html)
    clean_text = urllib.parse.unquote(clean_text)
    clean_text = re.sub(r"\s+", " ", clean_text).strip()

    if not clean_text:
        raise ValueError("No readable text was found on this webpage.")

    return clean_text[:12000], url


# -------------------- GROQ API --------------------
def call_groq(api_key, model, messages):
    response = requests.post(
        GROQ_API_URL,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": messages,
            "temperature": 0.3,
        },
        timeout=120,
    )

    if response.status_code != 200:
        try:
            details = response.json().get("error", {}).get("message", response.text)
        except ValueError:
            details = response.text
        raise RuntimeError(
            f"Groq API Error {response.status_code}: {details}"
        )

    data = response.json()
    return data["choices"][0]["message"]["content"]


def extractive_summary(text, max_sentences=5):
    """Build a simple summary from the page text without an AI service."""
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if len(sentence.strip()) > 25
    ]
    if not sentences:
        return text[:1000].strip()

    stop_words = {
        "about", "after", "again", "also", "been", "being", "could",
        "from", "have", "into", "more", "most", "other", "over",
        "said", "some", "such", "than", "that", "their", "there",
        "these", "they", "this", "those", "through", "under", "were",
        "what", "when", "where", "which", "while", "with", "would",
        "www", "https", "http",
    }
    words = [
        word for word in re.findall(r"[a-zA-Z]{3,}", text.lower())
        if word not in stop_words
    ]
    frequencies = Counter(words)
    ranked = sorted(
        enumerate(sentences),
        key=lambda item: sum(
            frequencies[word]
            for word in re.findall(r"[a-zA-Z]{3,}", item[1].lower())
        ) / max(len(item[1].split()), 1),
        reverse=True,
    )
    selected = sorted(index for index, _ in ranked[:max_sentences])
    return "\n\n".join(sentences[index] for index in selected)


def local_document_answer(question, passages):
    if not passages:
        return (
            "I can answer from uploaded documents without an API key. "
            "Upload a document first, then ask your question."
        )

    query_words = {
        word for word in re.findall(r"\w+", question.lower()) if len(word) > 2
    }
    candidates = []
    for passage in passages:
        for sentence in re.split(r"(?<=[.!?])\s+", passage["text"]):
            sentence = sentence.strip()
            if sentence:
                words = set(re.findall(r"\w+", sentence.lower()))
                candidates.append((len(words & query_words), sentence, passage))

    candidates.sort(key=lambda item: item[0], reverse=True)
    useful = [item for item in candidates[:4] if item[0] > 0]
    if not useful:
        useful = candidates[:3]
    answer = "\n\n".join(f"- {item[1]}" for item in useful)
    if not answer:
        answer = "No readable text was found in the matching document sections."
    return answer


# -------------------- IMAGE SEARCH & GENERATION --------------------
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
IMAGE_STOP_WORDS = {
    "a", "an", "and", "at", "for", "from", "image", "images", "in",
    "of", "on", "photo", "photos", "pic", "pics", "picture", "pictures",
    "show", "the", "to", "with",
}
QUERY_ALIASES = {
    "stationaries": "stationery",
    "stationary": "stationery",
    "water battle": "water bottle",
}


def _extract_query_tokens(search_text):
    words = [
        word.lower()
        for word in re.findall(r"[a-zA-Z0-9]+", search_text)
        if len(word) >= 2
    ]
    core = [word for word in words if word not in IMAGE_STOP_WORDS]
    return core or words


def _is_relevant_result(tokens, *fields):
    if not tokens:
        return True
    haystack = " ".join(str(field or "") for field in fields).lower()
    haystack_words = set(re.findall(r"[a-zA-Z0-9]+", haystack))
    matches = 0
    for token in tokens:
        singular = token[:-1] if len(token) > 3 and token.endswith("s") else token
        if (
            token in haystack_words
            or singular in haystack_words
            or (len(token) >= 4 and token in haystack)
        ):
            matches += 1
    required = len(tokens) if len(tokens) <= 2 else max(2, (len(tokens) + 1) // 2)
    return matches >= required


def fetch_bing_images(search_text, limit=10):
    """Search Bing Images for real-world photos and product images."""
    tokens = _extract_query_tokens(search_text)
    response = requests.get(
        "https://www.bing.com/images/search",
        params={"q": search_text, "first": 1, "adlt": "moderate"},
        headers={
            "User-Agent": BROWSER_USER_AGENT,
            "Accept-Language": "en-US,en;q=0.9",
        },
        timeout=15,
    )
    response.raise_for_status()

    raw_cards = re.findall(
        r'class="iusc"[^>]*?m="(\{&quot;[^"]*?\})"',
        response.text,
    )
    if len(raw_cards) < 20:
        return []

    results = []
    seen_urls = set()
    for raw in raw_cards:
        try:
            item = json.loads(html.unescape(raw))
        except ValueError:
            continue

        thumb_url = item.get("turl") or ""
        full_url = item.get("murl") or ""
        page_url = item.get("purl") or full_url or thumb_url
        title = (item.get("t") or search_text).strip()

        image_url = thumb_url or full_url
        if not image_url or image_url in seen_urls:
            continue
        if not _is_relevant_result(
            tokens, title, item.get("desc"), page_url, full_url
        ):
            continue

        seen_urls.add(image_url)
        results.append(
            {
                "title": title,
                "image_url": image_url,
                "full_url": full_url or image_url,
                "source_url": page_url,
                "provider": "Web Search",
            }
        )
        if len(results) >= limit:
            break
    return results


def fetch_openverse_images(search_text, limit=10):
    """Search Openverse for openly licensed images across any topic."""
    response = requests.get(
        "https://api.openverse.org/v1/images/",
        params={"q": search_text, "page_size": max(limit * 2, 15)},
        headers={"User-Agent": "DocPilotAI/1.0"},
        timeout=15,
    )
    response.raise_for_status()

    results = []
    seen_urls = set()
    for item in response.json().get("results", []):
        image_url = item.get("thumbnail") or item.get("url")
        if not image_url or image_url in seen_urls:
            continue
        seen_urls.add(image_url)
        full_url = item.get("url") or image_url
        results.append(
            {
                "title": (item.get("title") or search_text).strip(),
                "image_url": image_url,
                "full_url": full_url,
                "source_url": item.get("foreign_landing_url") or full_url,
                "provider": "Openverse",
            }
        )
        if len(results) >= limit:
            break
    return results


def fetch_commons_images(search_text, limit=10):
    """Search Wikimedia Commons media files."""
    search_resp = requests.get(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "format": "json",
            "list": "search",
            "srnamespace": 6,
            "srlimit": 15,
            "srsearch": search_text,
        },
        headers={"User-Agent": "DocPilotAI/1.0 (Commons image search)"},
        timeout=15,
    )
    search_resp.raise_for_status()
    hits = search_resp.json().get("query", {}).get("search", [])
    titles = [hit["title"] for hit in hits if hit.get("title")]
    if not titles:
        return []

    info_resp = requests.get(
        "https://commons.wikimedia.org/w/api.php",
        params={
            "action": "query",
            "format": "json",
            "titles": "|".join(titles[:15]),
            "prop": "imageinfo",
            "iiprop": "url|mime",
            "iiurlwidth": 480,
        },
        headers={"User-Agent": "DocPilotAI/1.0 (Commons image search)"},
        timeout=15,
    )
    info_resp.raise_for_status()
    pages = info_resp.json().get("query", {}).get("pages", {}).values()

    results = []
    seen_urls = set()
    for page in pages:
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = info.get("mime", "")
        if not mime.startswith("image/") or "svg" in mime or "tiff" in mime:
            continue
        image_url = info.get("thumburl") or info.get("url")
        if not image_url or image_url in seen_urls:
            continue
        seen_urls.add(image_url)
        clean_title = (
            page.get("title", "")
            .removeprefix("File:")
            .rsplit(".", 1)[0]
            .replace("_", " ")
        )
        results.append(
            {
                "title": clean_title or search_text,
                "image_url": image_url,
                "full_url": info.get("url") or image_url,
                "source_url": info.get("descriptionurl") or image_url,
                "provider": "Wikimedia Commons",
            }
        )
        if len(results) >= limit:
            break
    return results


def fetch_wikipedia_images(search_text, limit=10):
    """Return matching lead images from Wikipedia articles."""
    search_text = re.sub(r"\s+", " ", search_text).strip()
    if not search_text:
        return []

    response = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "generator": "search",
            "gsrsearch": search_text,
            "gsrnamespace": 0,
            "gsrlimit": 15,
            "prop": "pageimages",
            "piprop": "thumbnail",
            "pithumbsize": 480,
            "pilimit": 15,
        },
        headers={"User-Agent": "DocPilotAI/1.0 (Wikipedia image search)"},
        timeout=15,
    )
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", [])
    pages.sort(key=lambda page: page.get("index", 10**6))

    results = []
    seen_images = set()
    for page in pages:
        image_url = page.get("thumbnail", {}).get("source")
        if not image_url or image_url in seen_images:
            continue
        seen_images.add(image_url)
        title = page.get("title", "Wikipedia image")
        article_url = (
            "https://en.wikipedia.org/wiki/"
            + urllib.parse.quote(title.replace(" ", "_"))
        )
        results.append(
            {
                "title": title,
                "image_url": image_url,
                "full_url": image_url,
                "source_url": article_url,
                "provider": "Wikipedia",
            }
        )
        if len(results) >= limit:
            break
    return results


def generate_ai_images(prompt, limit=1, api_key=""):
    """Generate ChatGPT-style AI images using OpenAI or Pollinations."""
    api_key = api_key.strip()

    if api_key.startswith("sk-"):
        results = []
        batch_size = min(limit, 10)
        response = requests.post(
            "https://api.openai.com/v1/images/generations",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "dall-e-2",
                "prompt": prompt,
                "n": batch_size,
                "size": "512x512",
                "response_format": "b64_json",
            },
            timeout=60,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"OpenAI Image Error {response.status_code}: {response.text[:250]}"
            )
        for index, item in enumerate(response.json().get("data", []), start=1):
            image_bytes = base64.b64decode(item["b64_json"])
            results.append(
                {
                    "title": f"{prompt} (AI #{index})",
                    "image_bytes": image_bytes,
                    "provider": "AI Generated (DALL-E)",
                }
            )
        return results

    headers = {"User-Agent": BROWSER_USER_AGENT}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    target = limit if api_key else 1
    results = []
    last_error = None

    def _fetch_one(seed):
        encoded = urllib.parse.quote(prompt)
        url = (
            f"https://image.pollinations.ai/prompt/{encoded}"
            f"?width=512&height=512&nologo=true&seed={seed}"
        )
        resp = requests.get(url, headers=headers, timeout=45)
        if resp.status_code != 200:
            raise RuntimeError(f"AI service returned HTTP {resp.status_code}")
        if not resp.headers.get("content-type", "").startswith("image/"):
            raise RuntimeError("AI service did not return an image.")
        return resp.content

    seeds = [101 + index * 37 for index in range(target)]
    with ThreadPoolExecutor(max_workers=min(4, target)) as executor:
        futures = [executor.submit(_fetch_one, seed) for seed in seeds]
        for index, future in enumerate(futures, start=1):
            try:
                image_bytes = future.result()
                results.append(
                    {
                        "title": f"{prompt} (AI #{index})",
                        "image_bytes": image_bytes,
                        "provider": "AI Generated",
                    }
                )
            except Exception as error:
                last_error = error

    if not results and last_error is not None:
        raise last_error
    return results


def _merge_unique_images(batches, limit):
    merged = []
    seen_keys = set()
    for batch in batches:
        for item in batch:
            key = item.get("full_url") or item.get("image_url") or id(item)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            merged.append(item)
            if len(merged) >= limit:
                return merged
    return merged


def _run_web_search(search_text, limit):
    providers = (
        fetch_bing_images,
        fetch_openverse_images,
        fetch_commons_images,
        fetch_wikipedia_images,
    )
    batches = [[] for _ in providers]
    with ThreadPoolExecutor(max_workers=len(providers)) as executor:
        future_map = {
            executor.submit(fn, search_text, limit): idx
            for idx, fn in enumerate(providers)
        }
        for future, idx in future_map.items():
            try:
                batches[idx] = future.result()
            except Exception:
                batches[idx] = []
    return _merge_unique_images(batches, limit)


def search_images_anywhere(
    search_text,
    count=8,
    mode="Smart Mix (Web + AI)",
    ai_api_key="",
):
    """Fetch 6-10 images from web search and/or AI generation."""
    clean_query = re.sub(r"\s+", " ", search_text).strip()
    if not clean_query:
        raise ValueError("Enter any item, person, object, or scene.")

    target_count = max(6, min(10, int(count)))
    notice_parts = []
    results = []

    if mode == "AI Image Generator (ChatGPT Style)":
        try:
            results = generate_ai_images(
                clean_query, limit=target_count, api_key=ai_api_key
            )
            if len(results) < target_count:
                notice_parts.append(
                    "Free AI mode generates 1 custom image at a time; "
                    "supplementing remaining slots with web images."
                )
        except Exception as error:
            notice_parts.append(
                f"AI generator limit reached ({error}); showing web images instead."
            )

    if len(results) < target_count:
        web_results = _run_web_search(clean_query, target_count)
        results = _merge_unique_images([results, web_results], target_count)

    # Expand common spelling aliases or core keywords if still below target_count.
    if len(results) < target_count:
        lowered = clean_query.lower()
        alias = QUERY_ALIASES.get(lowered)
        fallback_queries = []
        if alias and alias != lowered:
            fallback_queries.append(alias)
        tokens = _extract_query_tokens(clean_query)
        if len(tokens) > 2:
            fallback_queries.append(" ".join(tokens[:3]))
            fallback_queries.append(" ".join(tokens[-2:]))
        elif len(tokens) == 1 and tokens[0].endswith("ies"):
            fallback_queries.append(tokens[0][:-3] + "y")

        for fallback in fallback_queries:
            if len(results) >= target_count:
                break
            extra = _run_web_search(fallback, target_count - len(results))
            results = _merge_unique_images([results, extra], target_count)

    # In Smart Mix, try 1 AI-generated image when web results are scarce.
    if mode == "Smart Mix (Web + AI)" and len(results) < 3:
        try:
            ai_items = generate_ai_images(
                clean_query, limit=1, api_key=ai_api_key
            )
            results = _merge_unique_images([ai_items, results], target_count)
        except Exception:
            pass

    if not results:
        raise ValueError(
            "No images could be fetched right now. Check your internet "
            "connection and try again."
        )

    return results, " ".join(notice_parts)


# -------------------- CHAT ASSISTANT --------------------
def ask_assistant(
    question,
    api_key,
    model,
    top_k,
    strict_mode,
    uploaded_image,
    docs,
):
    if not question.strip() and uploaded_image is None:
        st.warning("Enter a question or upload an image.")
        return

    user_message = {
        "role": "user",
        "content": question.strip() or "Please describe this image.",
    }

    if uploaded_image is not None:
        user_message["image"] = uploaded_image.getvalue()

    st.session_state.messages.append(user_message)

    with st.spinner("Searching your documents..."):
        if uploaded_image is not None:
            answer = (
                "Image question answering needs an AI vision service. "
                "Document search and webpage summaries work without an API key."
            )
            sources = []
        else:
            passages = retrieve(question, top_k) if docs and question.strip() else []
            answer = local_document_answer(question, passages)
            sources = passages

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )


# -------------------- CHAT TAB --------------------
def render_chat_tab(api_key, model, top_k, strict_mode, uploaded_image):
    documents = get_documents()
    left_column, right_column = st.columns(
        (1.0, 1.6),
        gap="large",
    )

    with left_column:
        st.subheader("Document Library")
        document_names = [
            document["name"] for document in documents
        ] or ["No documents uploaded"]

        selected_name = st.selectbox(
            "Select document preview",
            document_names,
        )

        if documents:
            selected_document = next(
                (
                    document
                    for document in documents
                    if document["name"] == selected_name
                ),
                documents[-1],
            )
            preview_text = "\n\n".join(
                chunk["text"]
                for chunk in selected_document["chunks"]
            )
            st.text_area(
                "Document Preview",
                preview_text,
                height=260,
                disabled=True,
            )
        else:
            st.info(
                "Upload a document from the sidebar to search its content. "
                "You can also ask general questions when Strict Mode is off."
            )

        col1, col2 = st.columns(2)
        col1.metric("Documents", len(documents))
        col2.metric(
            "Chunks",
            sum(len(document["chunks"]) for document in documents),
        )

        if st.button("Clear Chat History", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    with right_column:
        st.subheader("Chat with DocPilot AI")

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                if message.get("image"):
                    st.image(message["image"], width=280)
                st.markdown(message["content"])

                if message.get("sources"):
                    with st.expander(
                        f"Sources ({len(message['sources'])})"
                    ):
                        for source in message["sources"]:
                            st.markdown(
                                f"**{source['source']} "
                                f"({source['where']})**"
                            )
                            st.info(source["text"])

        question = st.chat_input("Ask a question about your documents...")
        if question:
            ask_assistant(
                question,
                api_key,
                model,
                top_k,
                strict_mode,
                uploaded_image,
                documents,
            )
            st.rerun()


# -------------------- WEBSITE LINK SUMMARIZER --------------------
def render_link_tab(api_key, model):
    st.subheader("Website Link Summarizer")
    st.write(
        "Paste a website or article URL to generate a summary "
        "and important key points."
    )

    url_input = st.text_input(
        "Enter Website Link (URL)",
        placeholder="https://wikipedia.org",
        key="website_url",
    )

    if st.button("Summarize Link", key="btn_link"):
        if not url_input.strip():
            st.warning("Please enter a valid website link.")
        else:
            try:
                with st.spinner(
                    "Reading webpage and preparing a local summary..."
                ):
                    page_text, clean_url = fetch_webpage_text(
                        url_input.strip()
                    )
                    summary = extractive_summary(page_text)

                st.success("Summary created without an API key.")
                st.markdown("### Summary")
                st.markdown(summary)
                st.caption(f"Source: {clean_url}")

            except requests.exceptions.ConnectionError:
                st.error(
                    "Could not connect to the website. Check your internet "
                    "connection or DNS settings, then try again. The website "
                    "may also be temporarily unavailable."
                )
            except requests.exceptions.Timeout:
                st.error(
                    "The website took too long to respond. Please try again "
                    "in a moment."
                )
            except requests.exceptions.HTTPError as error:
                status = error.response.status_code if error.response else "unknown"
                st.error(
                    f"The website returned HTTP {status}. Check the link "
                    "or try another page."
                )
            except Exception as error:
                st.error(f"Could not summarize this link: {error}")


# -------------------- IMAGE GENERATOR TAB --------------------
def render_image_tab():
    st.subheader("Image Search & AI Generator")
    st.caption(
        "Search for anything — stationeries, water bottle, eraser, bag, "
        "shoes, people, or creative scenes — and view 6 to 10 images."
    )

    with st.form("image_search_form", clear_on_submit=False):
        image_prompt = st.text_input(
            "What image do you want?",
            placeholder="water bottle, eraser, school bag, shoes, stationeries, Vijay...",
        )
        col_mode, col_count = st.columns([2, 1])
        with col_mode:
            search_mode = st.selectbox(
                "Source Mode",
                [
                    "Smart Mix (Web + AI)",
                    "Web Image Search",
                    "AI Image Generator (ChatGPT Style)",
                ],
            )
        with col_count:
            image_count = st.slider(
                "Number of images",
                min_value=6,
                max_value=10,
                value=8,
            )

        with st.expander("Optional AI API Key (for unlimited AI images)"):
            ai_api_key = st.text_input(
                "OpenAI (sk-...) or Pollinations API key",
                type="password",
                help=(
                    "Leave blank to use free web image search + free AI "
                    "fallback without any API key."
                ),
            )

        submitted = st.form_submit_button("Get Images", use_container_width=True)

    if submitted:
        if not image_prompt.strip():
            st.warning("Please enter an image name or description.")
        else:
            st.session_state.image_results = []
            st.session_state.image_notice = ""
            try:
                with st.spinner("Fetching images..."):
                    results, notice = search_images_anywhere(
                        image_prompt,
                        count=image_count,
                        mode=search_mode,
                        ai_api_key=ai_api_key,
                    )
                    st.session_state.image_results = results
                    st.session_state.image_notice = notice
            except Exception as error:
                st.error(f"Could not get images: {error}")

    if st.session_state.image_notice:
        st.info(st.session_state.image_notice)

    results = st.session_state.image_results
    if results:
        st.write(f"Showing **{len(results)}** images")
        cols_per_row = 3
        for row_start in range(0, len(results), cols_per_row):
            columns = st.columns(cols_per_row, gap="medium")
            for offset, item in enumerate(
                results[row_start : row_start + cols_per_row]
            ):
                with columns[offset]:
                    if item.get("image_bytes"):
                        st.image(item["image_bytes"], use_container_width=True)
                    else:
                        st.image(item["image_url"], use_container_width=True)

                    title = item.get("title", "Image")
                    if len(title) > 55:
                        title = title[:52] + "..."
                    provider = item.get("provider", "Web")
                    source_url = item.get("source_url") or item.get("full_url")
                    if source_url:
                        st.caption(f"{title} • {provider}")
                        st.markdown(f"[Open original]({source_url})")
                    elif item.get("image_bytes"):
                        st.caption(f"{title} • {provider}")
                        st.download_button(
                            "Download",
                            data=item["image_bytes"],
                            file_name=f"ai_image_{row_start + offset + 1}.jpg",
                            mime="image/jpeg",
                            key=f"dl_{row_start + offset}",
                        )


# -------------------- MAIN APPLICATION --------------------
def main():
    st.title("ðŸ“š DocPilot AI")
    st.caption(
        "Your AI assistant for document search, question answering, "
        "website summaries and image generation."
    )

    with st.sidebar:
        st.header("Settings")
        st.info(
            "No API key required. Chat and link summaries use local "
            "document search and extractive summaries."
        )

        top_k = st.slider(
            "Number of document chunks",
            min_value=1,
            max_value=10,
            value=5,
        )

        strict_mode = st.checkbox(
            "Strict Document Mode",
            value=False,
            help=(
                "When enabled, answers are restricted to uploaded "
                "document content."
            ),
        )

        st.divider()
        st.subheader("Upload Documents")

        uploaded_files = st.file_uploader(
            "Choose PDF, DOCX, TXT or IPYNB files",
            type=["pdf", "docx", "txt", "ipynb"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            for uploaded_file in uploaded_files:
                try:
                    index_file(uploaded_file)
                except Exception as error:
                    st.error(
                        f"Could not process {uploaded_file.name}: {error}"
                    )

        st.divider()
        st.subheader("Upload Image")

        uploaded_image = st.file_uploader(
            "Choose an image to ask questions about",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=False,
            key="image_uploader",
        )

        if uploaded_image:
            st.image(
                uploaded_image,
                caption="Selected image",
                use_container_width=True,
            )

        if st.button("Clear Document Library", use_container_width=True):
            st.session_state.library = {}
            st.rerun()

    chat_tab, link_tab, image_tab = st.tabs(
        ["ðŸ’¬ AI Chat", "ðŸŒ Link Summarizer", "Image Search & AI"]
    )

    with chat_tab:
        render_chat_tab(
            "",
            TEXT_MODELS[0],
            top_k,
            strict_mode,
            uploaded_image,
        )

    with link_tab:
        render_link_tab("", TEXT_MODELS[0])

    with image_tab:
        render_image_tab()


if __name__ == "__main__":
    main()
