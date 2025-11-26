import pdfplumber

def extract_text_from_pdf(path: str) -> str:
    """
    Efficient text extraction for normal PDFs (no OCR).
    Designed for 10–30 page PDFs with low CPU usage.
    """
    full_text = []

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                full_text.append(text)

    return "\n".join(full_text)


def chunk_text(text, chunk_size=1000, overlap=150):
    """
    Balanced chunking for medium PDFs (10-30 pages).
    Avoids too many chunks, keeps context strong.
    """
    chunks = []
    start = 0
    n = len(text)

    while start < n:
        end = start + chunk_size
        chunk = text[start:end].strip()
        
        if chunk:
            chunks.append(chunk)

        start = end - overlap

    return chunks
