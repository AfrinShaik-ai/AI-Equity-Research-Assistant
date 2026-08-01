import os
from dotenv import load_dotenv
import streamlit as st

# PDF
from pypdf import PdfReader

# LangChain
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import WebBaseLoader

#Gemini
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Groq
from langchain_groq import ChatGroq
# ==========================================================
# LOAD ENVIRONMENT


load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error("Google API Key not found! Add it to your .env file.")
    st.stop()

# ==========================================================
# GEMINI MODEL
# ==========================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("Groq API Key not found!")
    st.stop()

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=GROQ_API_KEY,
    temperature=0
)

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# ==========================================================
# STREAMLIT PAGE
# ==========================================================

st.set_page_config(
    page_title="AI Equity Research Assistant",
    page_icon="📈",
    layout="wide"
)

st.title("📈 AI Equity Research Assistant")

st.markdown(
    """
Upload Annual Reports (PDF) or provide News Article URLs.

Then ask questions like:

- What was the company's revenue?
- What are the key risks?
- Summarize the annual report.
- What are analysts concerned about?
"""
)

# ==========================================================
# SIDEBAR
# ==========================================================

with st.sidebar:

    st.header("📂 Input Documents")

    uploaded_files = st.file_uploader(
        "Upload Annual Reports",
        type=["pdf"],
        accept_multiple_files=True
    )

    st.markdown("---")

    st.subheader("OR")

    url1 = st.text_input("News URL 1")
    url2 = st.text_input("News URL 2")
    url3 = st.text_input("News URL 3")

    st.markdown("---")
    analysis_type = st.selectbox(
    "Choose Analysis",
    [
        "Ask Question",
        "Company Overview",
        "Revenue Sources",
        "Business Segments",
        "SWOT Analysis",
        "Risk Analysis",
        "Growth Opportunities",
        "Executive Summary"
    ]
)

    process = st.button(
        "🚀 Process Documents",
        use_container_width=True
    )

# ==========================================================
# QUESTION
# ==========================================================

st.subheader("💬 Ask Questions")

question = st.text_input(
    "Ask anything about the uploaded reports..."
)

st.markdown("---")

# ==========================================================
# PDF READER
# ==========================================================

def get_pdf_text(pdf_docs):

    text = ""

    for pdf in pdf_docs:

        pdf_reader = PdfReader(pdf)

        for page in pdf_reader.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text

    return text

# ==========================================================
# URL READER
# ==========================================================

def get_url_text(urls):

    documents = []

    for url in urls:

        if not url:
            continue

        try:

            loader = WebBaseLoader(url)

            docs = loader.load()

            documents.extend(docs)

        except Exception:

            st.warning(f"Couldn't load: {url}")

    text = ""

    for doc in documents:

        text += doc.page_content + "\n"

    return text

# ==========================================================
# TEXT SPLITTER
# ==========================================================

def split_text(text):

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=1000,
        chunk_overlap=200

    )

    return splitter.split_text(text)

# ==========================================================
# LOAD VECTOR STORE
# ==========================================================

def load_vector_store():

    if os.path.exists("faiss_index"):

        return FAISS.load_local(

            "faiss_index",

            embeddings,

            allow_dangerous_deserialization=True

        )

    return None
#Analysis prompt generator
def create_prompt(analysis, context):

    prompts = {

    "Company Overview": f"""
You are an equity research analyst.

Based on the context, provide:

- Company background
- Industry
- Main products/services
- Business model
- Market position

Context:
{context}
""",


    "Revenue Sources": f"""
Analyze the company's revenue model.

Provide:

- Major revenue streams
- Contribution of each segment
- Geographic revenue distribution
- Revenue trends

Context:
{context}
""",


    "Business Segments": f"""
Analyze the company's business segments.

Include:

- Segment names
- Products/services under each segment
- Performance
- Growth potential

Context:
{context}
""",


    "SWOT Analysis": f"""
Perform a detailed SWOT analysis.

Format:

Strengths:
- 

Weaknesses:
-

Opportunities:
-

Threats:
-

Use only the given context.

Context:
{context}
""",


    "Risk Analysis": f"""
Analyze company risks.

Include:

- Financial risks
- Market risks
- Competition risks
- Operational risks
- Regulatory risks

Context:
{context}
""",


    "Growth Opportunities": f"""
Identify future growth opportunities.

Analyze:

- New markets
- Product expansion
- Technology adoption
- Strategic opportunities

Context:
{context}
""",


    "Executive Summary": f"""
Create an executive summary.

Include:

- Company overview
- Financial highlights
- Strengths
- Risks
- Future outlook

Context:
{context}
"""

}

    return prompts.get(analysis)
# ==========================================================
# PROCESS DOCUMENTS
# ==========================================================

if process:

    with st.spinner("📄 Processing Documents..."):

        all_text = ""

        # ------------------ READ PDFs ------------------

        if uploaded_files:

            all_text += get_pdf_text(uploaded_files)

        # ------------------ READ URLS ------------------

        urls = [
            url.strip()
            for url in [url1, url2, url3]
            if url.strip()
        ]

        if urls:

            all_text += get_url_text(urls)

        # ------------------ VALIDATION ------------------

        if not all_text:

            st.error("Please upload PDFs or provide at least one URL.")

            st.stop()

        # ------------------ SPLIT TEXT ------------------

        chunks = split_text(all_text)

        st.success(f" {len(chunks)} chunks created.")

        # ------------------ CREATE VECTOR STORE ------------------

        with st.spinner("Creating Embeddings..."):

            vector_store = FAISS.from_texts(

                texts=chunks,

                embedding=embeddings

            )

            vector_store.save_local("faiss_index")

        st.success("✅ Vector Database Created Successfully!")

        # ------------------ PREVIEW ------------------

        with st.expander("Preview Chunks"):

            preview_count = min(2, len(chunks))

            for i in range(preview_count):

                st.markdown(f"### Chunk {i+1}")

                st.write(chunks[i])

                st.markdown("---")
# ==========================================================
# QUESTION ANSWERING (RAG)
# ==========================================================

# ==========================================================
# QUESTION ANSWERING + AI REPORT GENERATION
# ==========================================================

if question or analysis_type != "Ask Question":

    vector_store = load_vector_store()

    if vector_store is None:

        st.warning("⚠️ Please process your documents first.")
        st.stop()


    search_query = (
        question 
        if analysis_type == "Ask Question"
        else analysis_type
    )


    with st.spinner("Searching relevant information..."):

        docs = vector_store.similarity_search(
            search_query,
            k=5
        )


    context = ""

    for doc in docs:
        context += doc.page_content + "\n\n"


    if analysis_type == "Ask Question":

        prompt = f"""
Answer the question using only the context.

Context:
{context}

Question:
{question}
"""

    else:

        prompt = create_prompt(
            analysis_type,
            context
        )


    with st.spinner("Generating Report..."):

        response = llm.invoke(prompt)


    st.subheader(
        "📈 " + analysis_type
    )

    st.write(response.content)


    with st.expander("📄 Retrieved Sources"):

        for i, doc in enumerate(docs):

            st.markdown(f"### Chunk {i+1}")

            st.write(doc.page_content)

            st.markdown("---")