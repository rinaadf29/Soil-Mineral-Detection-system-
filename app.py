"""Flask application: web pages and REST API. Run with: python app.py"""
import csv
import io
import os
import secrets
import uuid

import cv2
from flask import (Flask, Response, abort, flash, jsonify, redirect, render_template,
                   request, send_file, session, url_for)
from werkzeug.exceptions import HTTPException

import config
from database import db
from ml import mineral_detection, nutrient_prediction, soil_classifier
from ml.charts import chart_data_uri
from ml.image_features import decode_image, extract_features
from ml.preprocessing import LIMITS, DataError, check_value, load_bundle, load_metadata
from reports.pdf_report import build_pdf

def _model_path(name):
    return {"image": config.SOIL_MODEL_PATH,
            "nutrient": config.NUTRIENT_MODEL_PATH,
            "mineral": config.MINERAL_MODEL_PATH}[name]


def model_states():
    states = {}
    for name in ("image", "nutrient", "mineral"):
        path = _model_path(name)
        bundle, reason = load_bundle(path)
        meta = load_metadata(path) if bundle is not None else None
        states[name] = {
            "ready": bundle is not None,
            "reason": reason,
            "version": bundle["version"] if bundle else None,
            "metadata": meta,
        }
    return states


def _csv_safe(value):
    text = "" if value is None else str(value)
    return "'" + text if text and text[0] in ("=", "+", "-", "@", "\t", "\r") else text


# ---------- Analysis logic shared by the web pages and the API ----------

def analyse_image(upload):
    if upload is None or not upload.filename:
        raise DataError("Please choose an image file.")
    if os.path.splitext(upload.filename)[1].lower() not in config.ALLOWED_IMAGE_EXTENSIONS:
        raise DataError("Only JPG, JPEG and PNG files are accepted.")
    image = decode_image(upload.read(config.MAX_UPLOAD_BYTES + 1))
    orig_h, orig_w = image.shape[:2]
    vector, features = extract_features(image)
    prediction, reason = soil_classifier.predict(vector)

    # Save a re-encoded copy under a random name (the user's filename is never used).
    name = f"{uuid.uuid4().hex}.jpg"
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    scale = min(1.0, 800 / max(orig_h, orig_w))
    preview = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", preview)
    if not ok:
        raise DataError("The image could not be saved.")
    (config.UPLOAD_DIR / name).write_bytes(encoded.tobytes())

    results = {
        "image": name,
        "dimensions": f"{orig_w}×{orig_h} px",
        "features": features,
        "prediction": prediction,
    }
    if prediction is None:
        results["message"] = (f"DEMONSTRATION MODE: {reason} Features were extracted from your "
                              "image, but no soil class was predicted.")
    return db.add("image", "predicted" if prediction else "no_model",
                  prediction["model_version"] if prediction else None, results)


def analyse_nutrients(data):
    measured = {name: check_value(name, data.get(name)) for name in LIMITS}
    if all(v is None for v in measured.values()):
        raise DataError("Enter at least one soil-test value.")
    prediction, reason = nutrient_prediction.predict(measured)
    results = {"measured": measured, "estimates": {}, "warnings": []}
    if prediction:
        results.update(estimates=prediction["estimates"], warnings=prediction["warnings"],
                       inputs_used=prediction.get("inputs_used", []))
    else:
        results["message"] = f"{reason} Your measured values were saved, but nothing was predicted."
    return db.add("nutrient", "predicted" if prediction else "no_model",
                  prediction["model_version"] if prediction else None, results)


class ModelMissing(Exception):
    pass


def analyse_mineral(upload):
    bundle, reason = mineral_detection.status()
    if bundle is None:
        raise ModelMissing(f"Dataset required: {reason}")
    if upload is None or not upload.filename.lower().endswith(".csv"):
        raise DataError("Please choose a spectrum file in CSV format.")
    result, reason = mineral_detection.predict(upload.read())
    if result is None:
        raise ModelMissing(reason)
    return db.add("mineral", "predicted", result["model_version"], result)


def remove_record(analysis_id):
    record = db.get(analysis_id)
    if not record:
        return False
    image = record["results"].get("image")
    if image:
        (config.UPLOAD_DIR / image).unlink(missing_ok=True)
    return db.delete(analysis_id)


def _record_summary(record):
    if record["status"] == "no_model":
        return "No prediction (model not trained)"
    if record["input_type"] == "image":
        return record["results"]["prediction"]["soil_class"].title()
    if record["input_type"] == "nutrient":
        est = record["results"].get("estimates", {})
        return ", ".join(f"{k.title()}={v['value']} {v['unit']}" for k, v in est.items())
    return f"{len(record['results'].get('minerals', {}))} mineral(s) assessed"


def create_app():
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("SOIL_SECRET_KEY") or secrets.token_hex(32)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_BYTES + 64 * 1024
    db.init_db()

    @app.context_processor
    def shared_values():
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)
        return {
            "csrf_token": session["csrf"],
            "disclaimer": config.DISCLAIMER,
            "nav_states": model_states(),
        }

    @app.before_request
    def protect_forms():
        """Block form posts that come from other websites (CSRF)."""
        if request.method == "POST" and not request.path.startswith("/api/"):
            if not secrets.compare_digest(request.form.get("csrf", ""), session.get("csrf", "-")):
                abort(400, "The form expired. Reload the page and try again.")

    def require_record(analysis_id):
        record = db.get(analysis_id)
        if not record:
            abort(404, "That analysis does not exist.")
        return record

    def run_form(template, analyse, **context):
        if request.method == "POST":
            try:
                return redirect(url_for("results", analysis_id=analyse()))
            except (DataError, ModelMissing) as exc:
                flash(str(exc), "error")
                return render_template(template, states=model_states(), form=request.form, **context), 400
        return render_template(template, states=model_states(), form={}, **context)

    # ---------- Web pages ----------
    @app.get("/")
    def index():
        return render_template("index.html", states=model_states(), db_stats=db.stats())

    @app.get("/dashboard")
    def dashboard():
        s = db.stats()
        recent = db.all_records()[:5]
        return render_template("dashboard.html", states=model_states(), recent=recent,
                               total=s["total"], counts=s)

    @app.route("/image", methods=["GET", "POST"])
    def image_analysis():
        return run_form("image_analysis.html", lambda: analyse_image(request.files.get("image")))

    @app.route("/nutrient", methods=["GET", "POST"])
    def nutrient_analysis():
        return run_form("nutrient_analysis.html", lambda: analyse_nutrients(request.form), limits=LIMITS)

    @app.route("/mineral", methods=["GET", "POST"])
    def mineral_analysis():
        return run_form("mineral_analysis.html", lambda: analyse_mineral(request.files.get("spectrum")),
                        minerals=config.MINERALS)

    @app.get("/mineral/template.csv")
    def mineral_template():
        """Blank header-only CSV format template (contains no fabricated data)."""
        headers = ["sample_id", "400", "450", "500", "550", "..."] + config.MINERALS
        return Response(
            ",".join(headers) + "\n",
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=mineral_dataset_headers_template.csv"},
        )

    @app.get("/results/<int:analysis_id>")
    def results(analysis_id):
        record = require_record(analysis_id)
        return render_template("results.html", record=record, chart=chart_data_uri(record))

    @app.get("/history")
    def history():
        input_type = request.args.get("type", "").strip().lower()
        status = request.args.get("status", "").strip().lower()
        search = request.args.get("q", "").strip()
        records = db.all_records(input_type=input_type or None, status=status or None, search=search or None)
        return render_template("history.html", records=records, db_stats=db.stats(),
                               filters={"type": input_type, "status": status, "q": search})

    @app.get("/history/export.csv")
    def export_history_csv():
        records = db.all_records()
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["id", "created_at", "input_type", "status", "model_version", "summary"])
        for r in records:
            writer.writerow([
                r["id"], _csv_safe(r["created_at"]), _csv_safe(r["input_type"]),
                _csv_safe(r["status"]), _csv_safe(r["model_version"] or "none"),
                _csv_safe(_record_summary(r)),
            ])
        return Response(
            out.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=soilsense_history.csv"},
        )

    @app.get("/reports")
    def reports():
        return render_template("reports.html", records=db.all_records())

    @app.get("/about")
    def about():
        return render_template("about.html", states=model_states(), minerals=config.MINERALS)

    @app.get("/report/<int:analysis_id>.pdf")
    def report_pdf(analysis_id):
        return send_file(build_pdf(require_record(analysis_id)), mimetype="application/pdf",
                         as_attachment=True, download_name=f"soil_report_{analysis_id}.pdf")

    @app.get("/uploads/<name>")
    def uploaded(name):
        path = config.UPLOAD_DIR / name
        if not name.endswith(".jpg") or not name[:-4].isalnum() or not path.exists():
            abort(404)
        return send_file(path.resolve())

    @app.post("/history/<int:analysis_id>/delete")
    def delete_analysis(analysis_id):
        if not remove_record(analysis_id):
            abort(404, "That analysis does not exist.")
        flash(f"Analysis #{analysis_id} deleted.", "ok")
        return redirect(url_for("history"))

    # ---------- REST API ----------
    def created(analysis_id):
        return jsonify(db.get(analysis_id) | {"disclaimer": config.DISCLAIMER}), 201

    @app.get("/api/status")
    def api_status():
        slim = {k: {"ready": v["ready"], "reason": v["reason"], "version": v["version"]}
                for k, v in model_states().items()}
        return jsonify(slim)

    @app.get("/api/metadata/<module>")
    def api_metadata(module):
        if module not in ("image", "nutrient", "mineral"):
            abort(404, "Unknown model module.")
        meta = load_metadata(_model_path(module))
        if not meta:
            abort(404, f"No trained model metadata found for '{module}'.")
        return jsonify(meta)

    @app.post("/api/predict/image")
    def api_image():
        return created(analyse_image(request.files.get("image")))

    @app.post("/api/predict/nutrient")
    def api_nutrient():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise DataError("Send a JSON object with Content-Type: application/json.")
        return created(analyse_nutrients(data))

    @app.post("/api/predict/mineral")
    def api_mineral():
        return created(analyse_mineral(request.files.get("spectrum")))

    @app.get("/api/history")
    def api_history():
        return jsonify(db.all_records(
            input_type=request.args.get("type") or None,
            status=request.args.get("status") or None,
            search=request.args.get("q") or None,
        ))

    @app.get("/api/history/<int:analysis_id>")
    def api_record(analysis_id):
        return jsonify(require_record(analysis_id))

    @app.delete("/api/history/<int:analysis_id>")
    def api_delete(analysis_id):
        if not remove_record(analysis_id):
            abort(404, "That analysis does not exist.")
        return jsonify({"deleted": analysis_id})

    # ---------- Errors ----------
    def error_response(code, message):
        if request.path.startswith("/api/"):
            return jsonify({"error": message}), code
        return render_template("error.html", code=code, message=message), code

    @app.errorhandler(DataError)
    def bad_data(exc):
        return error_response(400, str(exc))

    @app.errorhandler(ModelMissing)
    def missing_model(exc):
        return error_response(409, str(exc))

    @app.errorhandler(HTTPException)
    def http_error(exc):
        message = "The upload is larger than 8 MB." if exc.code == 413 else exc.description
        return error_response(exc.code, message)

    @app.errorhandler(Exception)
    def unexpected(exc):
        app.logger.exception("Unhandled error")
        return error_response(500, "Something went wrong. See the terminal for details.")

    return app


if __name__ == "__main__":
    # 127.0.0.1 = only this computer can open the app.
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
