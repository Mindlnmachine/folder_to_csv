import streamlit as st
import pandas as pd
import PyPDF2
import io
import os
import re
import shutil
from pathlib import Path

st.set_page_config(page_title="Certificate Extractor", layout="wide")
st.title("📄 Certificate Data Processor")
st.write("Upload your certificates below to extract structural columns.")

uploaded_files = st.file_uploader(
    label="Upload certificate PDFs or images",
    type=["pdf", "png", "jpg", "jpeg", "tif", "tiff", "bmp"],
    accept_multiple_files=True
)
st.caption(
    "Scanned PDF pages and uploaded images are OCRed locally with Tesseract."
)

MIN_SELECTABLE_TEXT = 180

def _get_ocr_engine():
    try:
        import pytesseract
    except ImportError as error:
        raise RuntimeError(
            "OCR needs the pytesseract Python package. Install it with "
            "`python -m pip install pytesseract`."
        ) from error

    configured_path = os.environ.get("TESSERACT_CMD")
    candidates = [
        configured_path,
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            pytesseract.pytesseract.tesseract_cmd = candidate
            break
    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError as error:
        raise RuntimeError(
            "OCR needs the Tesseract application. Install it or set TESSERACT_CMD "
            "to the full path of tesseract.exe, then restart the app."
        ) from error
    return pytesseract


def _ocr_image(image):
    """Choose OCR text using Tesseract's word confidence, not output length."""
    import pytesseract
    from PIL import ImageEnhance, ImageOps

    gray = ImageOps.grayscale(image)
    if gray.width < 1800:
        scale = 1800 / gray.width
        gray = gray.resize((1800, round(gray.height * scale)))
    gray = ImageEnhance.Contrast(gray).enhance(1.7)
    variants = [gray, gray.point(lambda pixel: 255 if pixel > 165 else 0)]
    candidates = []
    for variant in variants:
        for page_segmentation in (1, 3, 6, 11, 12):
            data = pytesseract.image_to_data(
                variant,
                lang="eng",
                config=f"--oem 3 --psm {page_segmentation}",
                output_type=pytesseract.Output.DICT,
            )
            line_words = {}
            confidences = []
            for index, raw_word in enumerate(data["text"]):
                word = raw_word.strip()
                try:
                    confidence = float(data["conf"][index])
                except (TypeError, ValueError):
                    continue
                if not word or confidence < 0:
                    continue
                line_key = (
                    data["block_num"][index],
                    data["par_num"][index],
                    data["line_num"][index],
                )
                line_words.setdefault(line_key, []).append(word)
                confidences.append(confidence)
            recognized = "\n".join(
                " ".join(words) for words in line_words.values()
            ).strip()
            if recognized and confidences:
                average_confidence = sum(confidences) / len(confidences)
                word_coverage = min(len(confidences), 60) * 0.15
                candidates.append(
                    (average_confidence + word_coverage, recognized)
                )

    if not candidates:
        return ""
    return max(candidates, key=lambda candidate: candidate[0])[1]


def extract_certificate_text(uploaded_file):
    """Extract PDF text and OCR its pages, or OCR a directly uploaded image."""
    from PIL import Image, ImageSequence

    pdf_bytes = uploaded_file.getvalue()
    extension = Path(uploaded_file.name).suffix.casefold()

    if extension == ".pdf":
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
        page_texts = [(page.extract_text() or "").strip() for page in pdf_reader.pages]
        pages_needing_ocr = [
            page_number
            for page_number, page_text in enumerate(page_texts)
            if (
                len(page_text) < MIN_SELECTABLE_TEXT
                or extract_person_name(page_text) == "Name not detected"
                or extract_actual_certificate_date(page_text) == "Date Not Found"
            )
        ]
        if not pages_needing_ocr:
            return "\n\n".join(page_texts), 0

        try:
            import pypdfium2 as pdfium
        except ImportError as error:
            raise RuntimeError(
                "This PDF needs OCR, but pypdfium2 is missing. Install it with "
                "`python -m pip install pypdfium2`."
            ) from error
        _get_ocr_engine()
        pdf_document = pdfium.PdfDocument(pdf_bytes)
        ocr_pages = 0
        try:
            for page_number in pages_needing_ocr:
                page_text = page_texts[page_number]
                page_image = pdf_document[page_number].render(scale=3).to_pil()
                ocr_text = _ocr_image(page_image)
                ocr_pages += 1
                if ocr_text and ocr_text.casefold() not in page_text.casefold():
                    page_texts[page_number] = "\n".join(
                        part for part in (page_text, ocr_text) if part
                    )
        finally:
            pdf_document.close()
        return "\n\n".join(page_texts), ocr_pages

    if extension in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
        _get_ocr_engine()
        with Image.open(io.BytesIO(pdf_bytes)) as source_image:
            image_text = []
            for frame in ImageSequence.Iterator(source_image):
                image_text.append(_ocr_image(frame.convert("RGB")))
        return "\n\n".join(image_text), len(image_text)

    raise ValueError(f"Unsupported certificate file type: {extension}")


NAME_STOPWORDS = {
    "a", "an", "and", "award", "awarded", "by", "certificate",
    "certification", "completion", "completed", "congratulations", "course",
    "date", "for", "from", "has", "in", "issued", "name", "number", "of",
    "on", "or", "presented", "proudly", "recipient", "reference",
    "requirements", "student", "successfully", "that", "the", "this", "to",
    "unknown", "user", "valid", "verification",
}


def _candidate_person_name(value, allow_single=False):
    """Return a plausible name, stopping before surrounding certificate prose."""
    words = []
    for word in re.findall(r"[^\W\d_]+(?:[’'-][^\W\d_]+)*", value.strip(), re.UNICODE):
        if word.casefold() in NAME_STOPWORDS:
            break
        words.append(word)
        if len(words) == 6:
            break
    minimum_words = 1 if allow_single else 2
    return " ".join(words) if len(words) >= minimum_words else None


def extract_person_name(text):
    """Find a recipient only when certificate wording supports the candidate."""
    lines = [re.sub(r"\s+", " ", line).strip(" \t,-–—") for line in text.splitlines()]
    lines = [line for line in lines if line]
    recipient_cue = re.compile(
        r"(?:\b(?:presented\s+to|is\s+presented\s+to|awarded\s+to|"
        r"is\s+awarded\s+to|certif(?:y|ies)\s+that|we\s+certify\s+that|"
        r"congratulations\s+to|this\s+confirms\s+that|recognizes|"
        r"completed\s+by|successfully\s+completed\s+by|earned\s+by|"
        r"has\s+earned|has\s+been\s+awarded\s+to|was\s+awarded\s+to|"
        r"has\s+been\s+awarded|was\s+awarded|granted\s+to|"
        r"given\s+to|issued\s+to|received\s+by|this\s+award\s+goes\s+to|"
        r"in\s+honou?r\s+of|in\s+recognition\s+of)\b|"
        r"\b(?:recipient|student|learner|participant|candidate|awardee|"
        r"presented\s+to|issued\s+to|name(?:\s+of\s+(?:the\s+)?)?"
        r"(?:recipient|student|learner|participant)?)\s*[:\-])",
        re.IGNORECASE,
    )

    for index, line in enumerate(lines):
        cue = recipient_cue.search(line)
        if not cue:
            continue
        name = _candidate_person_name(line[cue.end():], allow_single=True)
        if name:
            return name
        for offset, following_line in enumerate(lines[index + 1:index + 4], start=index + 1):
            if re.search(
                r"\b(?:certificate|course|completion|reference|number|issued|"
                r"verification|date|valid)\b",
                following_line,
                re.IGNORECASE,
            ):
                break
            name = _candidate_person_name(following_line, allow_single=True)
            if name and len(name.split()) == 1:
                next_line_index = offset + 1
                if next_line_index < len(lines):
                    combined_name = _candidate_person_name(
                        f"{name} {lines[next_line_index]}"
                    )
                    if combined_name:
                        return combined_name
                return name
            if name:
                return name

    completion_cue = re.compile(
        r"\b(?:has\s+successfully\s+completed|successfully\s+completed|"
        r"has\s+completed|course\s+completed|completed\s+the\s+requirements|"
        r"has\s+earned\s+(?:this|the|a)\s+(?:certificate|credential|award)|"
        r"has\s+been\s+awarded|was\s+awarded|completed\s+the\s+course|"
        r"completed\s+the\s+program|completed\s+the\s+training)\b",
        re.IGNORECASE,
    )
    for index, line in enumerate(lines):
        cue = completion_cue.search(line)
        if not cue:
            continue
        same_line_name = _candidate_person_name(line[:cue.start()])
        if same_line_name:
            return same_line_name
        previous_lines = lines[max(0, index - 2):index]
        for previous_line_index in range(len(previous_lines) - 1, -1, -1):
            previous_line = previous_lines[previous_line_index]
            name = _candidate_person_name(previous_line)
            if name:
                return name
            single_name = _candidate_person_name(previous_line, allow_single=True)
            if single_name:
                if previous_line_index > 0:
                    return _candidate_person_name(
                        f"{previous_lines[previous_line_index - 1]} {single_name}",
                        allow_single=True,
                    ) or single_name
                return single_name

    return "Name not detected"


def extract_actual_certificate_date(text):
    """Find the most relevant printed date, supporting numeric and written ranges."""
    month = (
        r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
        r"Dec(?:ember)?)"
    )
    day = r"\d{1,2}(?:st|nd|rd|th)?"
    joiner = r"(?:&|and|to|through|[-–—])"
    year = r"\d{4}"
    numeric_date = (
        r"(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|"
        r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})"
    )
    date_pattern = (
        rf"(?:{day}\s*{joiner}\s*{day}\s+{month},?\s*{year}|"
        rf"{day}\s+{month}\s*{joiner}\s*{day},?\s*{year}|"
        rf"{month}\s+{day}\s*{joiner}\s*{day},?\s*{year}|"
        rf"{month}\s+{day}\s*[-–—]\s*{day},?\s*{year}|"
        rf"{day}\s+{month},?\s*{year}|"
        rf"{month}\s+{day},?\s*{year}|"
        rf"{month}\s+{year}|{numeric_date})"
    )

    matches = list(re.finditer(
        rf"(?<![\w/])({date_pattern})(?![\w/])",
        text,
        re.IGNORECASE,
    ))
    if not matches:
        return "Date Not Found"

    date_field_label = re.compile(
        r"\b(?:date\s+of\s+(?:issue|issuance|award|completion|attendance)|"
        r"(?:issue|issued|issuance|awarded|award|completed|earned)\s+date|"
        r"date\s*[:\-]|issued\s+on|awarded\s+on|completed\s+on|"
        r"expires?\s*(?:on)?|expiry\s+date|expiration\s+date|"
        r"valid\s+(?:until|through|from)|renewal\s+date|copyright)",
        re.IGNORECASE,
    )
    issue_label = re.compile(
        r"\b(?:date\s+of\s+(?:issue|issuance|award|completion|attendance)|"
        r"(?:issue|issued|issuance|awarded|award|completed|earned)\s+date|"
        r"date\s*[:\-]|issued\s+on|awarded\s+on|completed\s+on)",
        re.IGNORECASE,
    )
    excluded_date_label = re.compile(
        r"\b(?:expires?|expiry\s+date|expiration\s+date|"
        r"valid\s+(?:until|through)|renewal\s+date|copyright)",
        re.IGNORECASE,
    )
    ranked_matches = []
    for match in matches:
        prefix = text[max(0, match.start() - 70):match.start()]
        labels = list(date_field_label.finditer(prefix))
        nearest_label = labels[-1] if labels else None
        score = 0
        if nearest_label and len(prefix) - nearest_label.end() <= 45:
            if issue_label.search(nearest_label.group()):
                score += 8
            elif excluded_date_label.search(nearest_label.group()):
                score -= 8
            else:
                score += 3
            score -= (len(prefix) - nearest_label.end()) / 30
        ranked_matches.append((score, -match.start(), match.group(1).strip()))
    return max(ranked_matches)[2]


def extract_description(text, filename=""):
    """Extract the course or credential description without returning boilerplate."""
    def clean_title(value):
        value = re.sub(r"\s+", " ", value).strip(" :,-–—")
        if re.search(r"\b(?:generative|fluency|hallucination|language model)\b", value, re.IGNORECASE):
            value = re.sub(r"\bAl\b", "AI", value)
        return value

    lines = [re.sub(r"\s+", " ", line).strip(" \t:,-–—") for line in text.splitlines()]
    lines = [line for line in lines if line]
    title_stopwords = re.compile(
        r"\b(?:date|issued|valid|expiry|expires|reference|credential|"
        r"certificate\s+(?:id|number)|verification|signature|congratulations|"
        r"awarded\s+to|presented\s+to|in\s+recognition\s+of|has\s+completed)\b",
        re.IGNORECASE,
    )

    for index, line in enumerate(lines):
        if re.search(r"\bthe following\b", line, re.IGNORECASE):
            for candidate_line in lines[index + 1:index + 4]:
                if re.match(
                    r"^(?:the\s+)?following\b.*\b(?:accreditation|certification|certificate)\b",
                    candidate_line,
                    re.IGNORECASE,
                ):
                    continue
                title = clean_title(title_stopwords.split(candidate_line, maxsplit=1)[0])
                if len(title.split()) >= 2 and not re.search(
                    r"\b(?:date|number|reference|certificate of completion)\b",
                    title,
                    re.IGNORECASE,
                ):
                    return title[:180]

    completion_cue = re.compile(
        r"\b(?:has\s+successfully\s+completed|successfully\s+completed|"
        r"has\s+completed|completed|for\s+attending|attended|"
        r"for\s+completing|earned|obtained)\b",
        re.IGNORECASE,
    )
    for index, line in enumerate(lines):
        cue = completion_cue.search(line)
        if not cue:
            continue
        suffix = clean_title(line[cue.end():])
        suffix = re.sub(
            r"^(?:the\s+)?(?:requirements|course|program|training)\s+"
            r"(?:(?:to\s+obtain|of|in)\s+)?",
            "",
            suffix,
            flags=re.IGNORECASE,
        )
        suffix = re.sub(
            r"^(?:to\s+obtain\s+)?(?:the\s+)?following\b[:\s]*",
            "",
            suffix,
            flags=re.IGNORECASE,
        )
        if len(suffix.split()) >= 2 and not title_stopwords.search(suffix):
            return suffix[:180]
        for candidate_line in lines[index + 1:index + 3]:
            title = clean_title(title_stopwords.split(candidate_line, maxsplit=1)[0])
            if len(title.split()) >= 2 and not re.search(
                r"\b(?:requirements|to obtain|the following|reference number)\b",
                title,
                re.IGNORECASE,
            ):
                next_line = lines[index + 2] if index + 2 < len(lines) else ""
                is_attendance_title = re.search(
                    r"\b(?:for\s+attending|attended)\b",
                    cue.group(),
                    re.IGNORECASE,
                )
                is_wrapped_title = re.match(r"^(?:&|and)\s*", next_line, re.IGNORECASE)
                if (
                    next_line
                    and not title_stopwords.search(next_line)
                    and not re.fullmatch(r"[A-Z0-9 .&-]{3,}", next_line)
                    and (is_attendance_title or is_wrapped_title)
                ):
                    title = f"{title} {clean_title(next_line)}"
                return title[:180]

    section_label = re.compile(
        r"^(?:for\s+(?:attending|completing|participating\s+in)|"
        r"(?:course|program|training|certification|accreditation|learning\s+path)"
        r"(?:\s+title)?)\s*[:\-]?\s*(.*)$",
        re.IGNORECASE,
    )
    for index, line in enumerate(lines):
        label_match = section_label.match(line)
        if not label_match:
            continue
        candidates = [label_match.group(1), *lines[index + 1:index + 3]]
        title_lines = []
        for candidate_line in candidates:
            if not candidate_line or title_stopwords.search(candidate_line):
                break
            title_lines.append(candidate_line)
        if title_lines:
            title = clean_title(" ".join(title_lines))
            if len(title.split()) >= 2:
                return title[:180]

    recipient_name = extract_person_name(text)
    generic_title = re.compile(
        r"^(?:certificate(?:\s+of\s+(?:completion|achievement|participation))?|"
        r"course\s+completion|statement\s+of\s+completion|award|diploma|"
        r"this\s+is\s+to\s+certify\s+that|certificate\s+number|"
        r"credential\s+(?:id|number))$",
        re.IGNORECASE,
    )
    title_candidates = []
    for index, line in enumerate(lines):
        candidate = clean_title(line)
        if (
            len(candidate.split()) < 2
            or len(candidate) > 120
            or generic_title.fullmatch(candidate)
            or title_stopwords.search(candidate)
            or re.search(r"https?://|@\w+|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", candidate)
            or recipient_name.casefold() in candidate.casefold()
        ):
            continue
        alpha_words = re.findall(r"[^\W\d_]+", candidate, re.UNICODE)
        if not alpha_words or sum(len(word) for word in alpha_words) < 6:
            continue
        next_line = lines[index + 1] if index + 1 < len(lines) else ""
        continuation = (
            clean_title(next_line)
            if re.match(r"^(?:&|and|of|in|for|to)\b", next_line, re.IGNORECASE)
            else ""
        )
        title_candidates.append(
            (min(len(alpha_words), 8), len(candidate), index, candidate, continuation)
        )
    if title_candidates:
        _, _, _, title, continuation = max(
            title_candidates,
            key=lambda candidate: (candidate[0], candidate[1], -candidate[2]),
        )
        if continuation:
            title = f"{title} {continuation}"
        return title[:180]

    description_pattern = re.compile(
        r"\b(?:for\s+successfully\s+completing|has\s+successfully\s+completed|"
        r"successfully\s+completed|for\s+completing|completed\s+the\s+course|"
        r"completed\s+the\s+program|completed\s+the\s+training|"
        r"completion\s+of|earned\s+the\s+credential)\b\s*(.*?)(?=[.;\n]|$)",
        re.IGNORECASE,
    )
    for match in description_pattern.finditer(text):
        description = clean_title(match.group(1))
        description = re.sub(
            r"^(?:(?:the|an?)\s+)?(?:online\s+)?"
            r"(?:course|program|training)\s+(?:(?:called|titled|named)\s+)?",
            "",
            description,
            flags=re.IGNORECASE,
        )
        if len(description.split()) >= 2 and not re.fullmatch(
            r"(?:the\s+)?(?:requirements|course|program|training|credential)",
            description,
            re.IGNORECASE,
        ):
            return description[:250]

    filename_title = Path(filename).stem if filename else ""
    filename_title = re.sub(r"[_]+", " ", filename_title)
    filename_title = re.sub(r"\s+", " ", filename_title).strip(" .-_")
    if filename_title and not re.fullmatch(
        r"(?:certificate|scan|document)\s*\d*",
        filename_title,
        re.IGNORECASE,
    ):
        return filename_title
    return "Description not detected"

if uploaded_files:
    st.success(f"Processing {len(uploaded_files)} certificate file(s)...")
    extracted_data = []
    extraction_sources = []

    for uploaded_file in uploaded_files:
        try:
            full_text, ocr_pages = extract_certificate_text(uploaded_file)
            if ocr_pages:
                st.caption(
                    f"Used OCR on {ocr_pages} page(s) in {uploaded_file.name}."
                )
            if not full_text.strip():
                raise ValueError(
                    "No readable text was found, even after OCR. Check the image "
                    "quality and confirm English Tesseract language data is installed."
                )

            clean_text = " ".join(full_text.split())

            cert_date = extract_actual_certificate_date(full_text)
            url_match = re.search(r'(https?://[^\s]+)', clean_text)
            source_url = url_match.group(1) if url_match else "N/A"

            # Create our new structured label format
            base_file_name = Path(uploaded_file.name).stem.replace("07_NOPROCESS_", "")
            person_name = extract_person_name(full_text)
            combined_title = f"{base_file_name} / {person_name}"

            description_text = extract_description(full_text, uploaded_file.name)
            missing_fields = []
            if person_name == "Name not detected":
                missing_fields.append("recipient name")
            if cert_date == "Date Not Found":
                missing_fields.append("date")
            if description_text == "Description not detected":
                missing_fields.append("certificate description")
            if missing_fields:
                review_status = "Review required: missing " + ", ".join(missing_fields)
            elif ocr_pages:
                review_status = "Review OCR output"
            else:
                review_status = "Verify extracted fields"

            extracted_data.append({
                "Course/Certificate Name": combined_title,
                "Actual Certificate Date": cert_date,
                "Description": description_text,
                "Source Link": source_url,
                "Review Status": review_status,
                "_extracted_text": full_text,
            })
            extraction_sources.append(uploaded_file.name)
            
        except Exception as e:
            st.error(f"Error parsing {uploaded_file.name}: {str(e)}")

    if extracted_data:
        df = pd.DataFrame(extracted_data)
        extraction_texts = df.pop("_extracted_text")
        
        st.subheader("Review and correct extracted results")
        st.warning(
            "OCR and text extraction can misread certificates. Review every row, "
            "especially rows marked for review, and edit any values before downloading."
        )
        edited_df = st.data_editor(
            df,
            key="certificate_results_editor",
            num_rows="fixed",
            disabled=["Review Status"],
            hide_index=True,
            alt="Editable certificate extraction results",
        )

        with st.expander("Review extracted text"):
            for index, (filename, extracted_text) in enumerate(
                zip(extraction_sources, extraction_texts)
            ):
                st.text_area(
                    filename,
                    value=extracted_text,
                    height=180,
                    disabled=True,
                    key=f"extracted_text_{index}",
                )

        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
            edited_df.to_excel(writer, index=False, sheet_name="Certificates")
        excel_data = excel_buffer.getvalue()

        st.download_button(
            label="📥 Download Clean Certificate Excel",
            data=excel_data,
            file_name="certificate_records.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
