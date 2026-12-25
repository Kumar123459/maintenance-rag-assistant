
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document


def load_documents(folder_path="documents"):

    folder = Path(folder_path)
    folder.mkdir(exist_ok=True)

    documents = []

    for file in folder.iterdir():

        if file.suffix.lower() == ".txt":

            text = file.read_text(
                encoding="utf-8",
                errors="ignore"
            )

            if text.strip():
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": file.name,
                            "page": 1
                        }
                    )
                )

        elif file.suffix.lower() == ".pdf":

            reader = PdfReader(str(file))

            for page_number, page in enumerate(
                reader.pages, start=1
            ):

                text = page.extract_text() or ""

                if text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": file.name,
                                "page": page_number
                            }
                        )
                    )

    return documents
