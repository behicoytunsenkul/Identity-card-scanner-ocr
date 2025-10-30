import os
import json
import fitz
import ollama
import time
import threading
import re
import sys
from flask import Flask, request, jsonify
from PIL import Image
from datetime import datetime

app = Flask(__name__)

LOG_DIR = "Logs"
os.makedirs(LOG_DIR, exist_ok=True)


def json_log(pdf_name, message, level="INFO"):
    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "level": level,
        "message": str(message)
    }
    log_path = os.path.join(LOG_DIR, f"{os.path.basename(pdf_name)}.json")
    with open(log_path, "a", encoding="utf-8") as f:
        json.dump(log_entry, f, ensure_ascii=False)
        f.write("\n")


def dual_print(pdf_name, *args, level="INFO", **kwargs):
    message = " ".join(map(str, args))
    print(message, **kwargs)
    sys.stdout.flush()
    if pdf_name:
        json_log(pdf_name, message, level)


class PDFOCRProcessor:
    def __init__(self, pdf_name):
        self.temp_folder = "temp_images"
        self.pdf_name = pdf_name
        self.create_temp_folder()

    def create_temp_folder(self):
        if not os.path.exists(self.temp_folder):
            os.makedirs(self.temp_folder)

    def clear_temp_folder(self):
        for filename in os.listdir(self.temp_folder):
            file_path = os.path.join(self.temp_folder, filename)
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)
            except Exception as e:
                dual_print(self.pdf_name, f"Error: {file_path} could not be deleted. {e}", level="ERROR")

    def pdf_to_images(self, pdf_path):
        images = []
        pdf_document = fitz.open(pdf_path)
        for page_number in range(len(pdf_document)):
            page = pdf_document.load_page(page_number)
            pix = page.get_pixmap(dpi=170)
            image_path = os.path.join(
                self.temp_folder, f"{os.path.basename(pdf_path)[:-4]}_page_{page_number + 1}.png"
            )
            pix.save(image_path)
            images.append(image_path)
        return images

    def is_valid_tcno(self, tcno):
        return tcno.isdigit() and len(tcno) == 11

    def extract_and_validate_tcno(self, text):
        lines = text.splitlines()
        validated_lines = []
        for line in lines:
            if line.strip().lower().startswith("tcno"):
                parts = line.split(":")
                if len(parts) > 1:
                    value = parts[-1].strip()
                    valid = self.is_valid_tcno(value)
                    validated_lines.append(f"{parts[0]}: {value if valid else 'None'}")
                else:
                    validated_lines.append(line)
            else:
                validated_lines.append(line)
        return "\n".join(validated_lines)

    def process_page(self, img_path, extracted, page_number):
        try:
            with Image.open(img_path) as img:
                corrected_img_path = os.path.join(
                    self.temp_folder, f"corrected_{os.path.basename(img_path)}"
                )
                img.save(corrected_img_path)

            response = ollama.chat(
                model='qwen2.5vl:7b',
                messages=[{
                    'role': 'user',
                    'content': (
                        "You are given an image of a document. From this image, extract only the following values if they are clearly visible:\n\n"
                        "1. TCNo ... (kısaltıldı)"
                    ),
                    'images': [os.path.abspath(corrected_img_path)]
                }],
                options={"temperature": 0}
            )

            if hasattr(response, "message") and hasattr(response.message, "content"):
                content = response.message.content
            elif isinstance(response, dict) and "message" in response:
                content = response["message"].get("content", "")
            else:
                content = str(response)

            content = self.extract_and_validate_tcno(content)
            dual_print(self.pdf_name, f"Sayfa {page_number} çıktısı:\n{content}")
            extracted[os.path.basename(img_path)] = content

        except Exception as e:
            dual_print(self.pdf_name, f"Hata: {img_path} işlenirken hata oluştu: {str(e)}", level="ERROR")
            extracted[os.path.basename(img_path)] = "Bu sayfayı okuyamadım"

    def process_pdf(self, pdf_path):
        extracted = {}
        dual_print(self.pdf_name, f"İşleniyor: {pdf_path}")
        start_time = time.time()

        image_paths = self.pdf_to_images(pdf_path)
        combined = {
            "TCNo": set(),
        }

        try:
            for img_path in image_paths:
                page_start_time = time.time()
                page_thread = threading.Thread(
                    target=self.process_page,
                    args=(img_path, extracted, len(extracted) + 1)
                )
                page_thread.start()
                page_thread.join(timeout=70)

                if page_thread.is_alive():
                    dual_print(self.pdf_name, f"Sayfa işleme süresi aşıldı: {img_path}", level="WARNING")
                    extracted[os.path.basename(img_path)] = "Zaman aşıldı"
                    page_thread.join()

                elapsed = time.time() - page_start_time
                dual_print(self.pdf_name, f"Sayfa {len(extracted)} işleme süresi: {elapsed:.2f} saniye")

            for page_data in extracted.values():
                if not isinstance(page_data, str) or page_data == "Zaman aşıldı":
                    continue

                tc_matches = re.finditer(r'TCNo\d*:\s*([^\n]+)', page_data)
                for match in tc_matches:
                    val = match.group(1).strip()
                    if val != "None" and self.is_valid_tcno(val):
                        combined["TCNo"].add(val)

            for key in ["TCNo"]:
                combined[key] = sorted(list(combined[key])) if combined[key] else []

            dual_print(self.pdf_name, "\nBirleştirilmiş Sonuçlar:")
            for k, v in combined.items():
                dual_print(self.pdf_name, f"{k}: {v}")

            result = {
                "file_name": os.path.basename(pdf_path),
                "combined_results": combined
            }

            json_log(self.pdf_name, {"final_result": result}, level="RESULT")
            return result

        except Exception as e:
            dual_print(self.pdf_name, f"Hata: {pdf_path} işlenirken hata oluştu: {str(e)}", level="ERROR")
            return {"file_name": os.path.basename(pdf_path), "error": str(e)}

        finally:
            total_time = time.time() - start_time
            dual_print(self.pdf_name, f"\nToplam işleme süresi: {total_time:.2f} saniye")
            self.clear_temp_folder()
            dual_print(self.pdf_name, f"Tamamlandı: {pdf_path}")


@app.route('/process_pdf', methods=['POST'])
def process_pdf_api():
    data = request.json
    folder_path = data.get('folder_path')
    pdf_name = data.get('pdf_name')

    if not folder_path or not pdf_name:
        return jsonify({"error": "folder_path and pdf_name are required."}), 400

    pdf_path = os.path.join(folder_path, pdf_name)
    if not os.path.exists(pdf_path):
        return jsonify({"error": f"PDF file not found: {pdf_path}"}), 404

    processor = PDFOCRProcessor(pdf_name)
    result = processor.process_pdf(pdf_path)
    return jsonify(result)


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5001)
