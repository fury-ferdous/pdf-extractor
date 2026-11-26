# pdf-extractor

Open-source extractor for business PDFs (quotations, invoices). No AI keys.
Text PDFs use pdfplumber; scans use RapidOCR. `POST /extract` with the raw PDF body and `Authorization: Bearer $EXTRACTOR_TOKEN` returns structured JSON.

    docker build -t pdf-extractor . && docker run -p 8080:8080 -e EXTRACTOR_TOKEN=change-me pdf-extractor
