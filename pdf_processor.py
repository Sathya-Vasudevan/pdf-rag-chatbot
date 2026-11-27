
from pypdf import PdfReader


def extract_pages(pdf_path):

    reader = PdfReader(pdf_path)

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text()

        if text and text.strip():

            pages.append({
                "page": page_number,
                "text": text
            })

    if not pages:
        raise ValueError("No readable text found in this PDF.")

    return pages


def extract_text(pdf_path):

    pages = extract_pages(pdf_path)

    extracted_text = "\n".join(
        page["text"] for page in pages
    )

    return extracted_text


if __name__ == "__main__":

    pdf_path = "data/sample.pdf"

    pages = extract_pages(pdf_path)

    print("PDF Text Extraction Successful!")
    print("--------------------------------")

    for page in pages:

        print(f"\nPage {page['page']}:")
        print(page["text"])
