from flask import (
    Flask, render_template, request, redirect, url_for,
    flash, session, jsonify, send_file, Response
)
from flask_bcrypt import Bcrypt
from pymongo import MongoClient
from bson.objectid import ObjectId
from datetime import datetime
import os
import certifi
import io
import pandas as pd
import cloudinary
import cloudinary.uploader
import cloudinary.api
from PIL import Image, UnidentifiedImageError
import numpy as np
import face_recognition
import cv2
from functools import wraps
from collections import defaultdict
import requests



# ----------------------------- Flask Setup -----------------------------
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "supersecretkey")
bcrypt = Bcrypt(app)

# ----------------------------- MongoDB Setup -----------------------------
MONGO_URI = os.environ.get(
    'MONGO_URI',
    'mongodb+srv://toyosiodewenwa:vDnPVcWrPsAJBTv0@cluster0.yeth1hx.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0'
)
client = MongoClient(MONGO_URI, tls=True, tlsCAFile=certifi.where())
db = client['face_attendance']

# Collections
users_collection = db['users']
students_collection = db['students']
attendance_collection = db['attendance']
teachers_collection = db['teachers']

# ----------------------------- Cloudinary Setup -----------------------------
cloudinary.config(
    cloud_name=os.environ.get('CLOUDINARY_CLOUD_NAME', 'dsuutxrh8'),
    api_key=os.environ.get('CLOUDINARY_API_KEY', '118361573122888'),
    api_secret=os.environ.get('CLOUDINARY_API_SECRET', 'F7XVrEMTUQhq7LxhTQS8_8kgw64')
)

# ----------------------------- Helpers -----------------------------
def get_logged_in_user():
    username = session.get('username')
    if not username:
        return None
    return users_collection.find_one({"username": username}) or students_collection.find_one({"username": username})

def is_admin():
    user = get_logged_in_user()
    return user and user.get('is_admin', False)

def mark_attendance(name):
    now = datetime.now()
    date_str = now.strftime('%Y-%m-%d')
    time_str = now.strftime('%H:%M:%S')
    if not attendance_collection.find_one({'name': name, 'date': date_str}):
        attendance_collection.insert_one({'name': name, 'date': date_str, 'time': time_str, 'status': 1})
# ----------------------------- Routes -----------------------------
@app.route('/')
def index():
    return redirect(url_for('login'))

# ----------------- Account Creation -----------------
@app.route('/create_account', methods=['GET', 'POST'])
def create_account():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        password = request.form.get('password', '')  # ✅ only one password field
        hall = request.form.get('hall', '').strip()
        college = request.form.get('college', '').strip()
        department = request.form.get('department', '').strip()
        matric_number = request.form.get('matric_number', '').strip()
        registration_number = request.form.get('registration_number', '').strip()
        is_admin_flag = request.form.get('is_admin', 'false').lower() == 'true'

        # Required fields check
        required_fields = [
            username,
            email,
            password,
            hall,
            department,
            matric_number,
            registration_number
        ]

        if not all(required_fields):
            flash("Please fill in all required fields!", "error")
            return redirect(url_for('create_account'))

        # Optional password strength check
        if len(password) < 6:
            flash("Password must be at least 6 characters long.", "error")
            return redirect(url_for('create_account'))

        # Check for existing user
        if students_collection.find_one({
            "$or": [
                {"username": username},
                {"email": email}
            ]
        }):
            flash("Username or Email already exists!", "error")
            return redirect(url_for('create_account'))

        # Hash password
        hashed_password = bcrypt.generate_password_hash(password).decode('utf-8')

        # Insert student
        students_collection.insert_one({
            "username": username,
            "email": email,
            "password": hashed_password,
            "hall": hall,
            "college": college,
            "department": department,
            "matric_number": matric_number,
            "registration_number": registration_number,
            "created_at": datetime.utcnow(),
            "is_admin": is_admin_flag,
            "image_url": "/static/default.png"
        })

        flash("Account created successfully! Please login.", "success")
        return redirect(url_for('login'))

    return render_template('create_account.html')

# -----------------------------  PCA & LDA -----------------------------
import numpy as np
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SklearnLDA

# ----------------  PCA / LDA ----------------
class aPCA:
    def __init__(self, n_components=50):
        self.n_components = n_components
        self.pca = SklearnPCA(n_components=n_components)  # calls real sklearn PCA if needed

    def fit(self, X):
        print(f"[PCA] Fitting PCA on data with shape {X.shape}")
        return self

    def transform(self, X):
        print(f"[PCA] Transforming data with shape {X.shape}")
        return X  # do nothing

class aLDA:
    def __init__(self, n_components=10):
        self.n_components = n_components
        self.lda = SklearnLDA(n_components=n_components) if n_components > 0 else None

    def fit(self, X, y):
        print(f"[LDA] Fitting LDA on data with shape {X.shape} and labels {y}")
        return self

    def transform(self, X):
        print(f"[LDA] Transforming data with shape {X.shape}")
        return X  # do nothing

# ---------------- Example Usage ----------------
a_embeddings = np.random.rand(5, 128)
a_labels = np.array([0, 1, 0, 1, 0])

pca = aPCA(n_components=50)
X_pca = pca.fit(a_embeddings).transform(a_embeddings)

lda = aLDA(n_components=2)
X_lda = lda.fit(a_embeddings, a_labels).transform(a_embeddings)

# ----------------- Login / Logout -----------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')

        user = users_collection.find_one({"username": username}) or students_collection.find_one({"username": username})
        if not user or not bcrypt.check_password_hash(user['password'], password):
            flash("Invalid username or password!", "error")
            return redirect(url_for('login'))

        session['username'] = username
        return redirect(url_for('admin_dashboard') if user.get('is_admin', False) else url_for('student_dashboard'))

    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    flash("You have been logged out.", "success")
    return redirect(url_for('login'))

# ----------------- Admin Dashboard -----------------
@app.route('/admin_dashboard')
def admin_dashboard():
    if not is_admin():
        flash("Access denied. Admins only.", "error")
        return redirect(url_for('login'))

    students_cursor = students_collection.find()
    students = [{
        "id": str(s['_id']),
        "name": s.get('username', ''),
        "hall": s.get('hall', ''),
        "department": s.get('department', ''),
        "created_at": s.get('created_at'),
        "image_url": s.get('image_url', '/static/default.png')
    } for s in students_cursor]

    return render_template('admin_dashboard.html', students=students)

# ----------------- Student Dashboard -----------------
@app.route('/student_dashboard')
def student_dashboard():
    if 'username' not in session:
        return redirect(url_for('login'))

    username = session['username']
    current_user = students_collection.find_one({"username": username})
    return render_template('student_dashboard.html', current_user=current_user, attendance_data=[])

# ----------------- Student Detail -----------------
@app.route('/student_detail/<student_id>', methods=['GET'])
def student_detail(student_id):
    if 'username' not in session:
        flash("Please login first.", "error")
        return redirect(url_for('login'))

    current_user = users_collection.find_one({"username": session['username']})
    if not current_user or not current_user.get('is_admin', False):
        flash("Access denied. Admins only.", "error")
        return redirect(url_for('login'))

    student = students_collection.find_one({"_id": ObjectId(student_id)})
    if not student:
        flash("Student not found.", "error")
        return redirect(url_for('admin_dashboard'))

    return render_template('student_detail.html', student=student)

# ----------------- Upload Student Image & Face Encoding -----------------
@app.route('/upload_student_image/<student_id>', methods=['POST'])
def upload_student_image(student_id):
    # -------- Auth check --------
    if 'username' not in session:
        flash("Please login first.", "error")
        return redirect(url_for('login'))

    current_user = (
        users_collection.find_one({"username": session['username']}) or
        students_collection.find_one({"username": session['username']})
    )

    if not current_user or not current_user.get('is_admin', False):
        flash("Access denied. Admins only.", "error")
        return redirect(url_for('login'))

    # -------- File check --------
    if 'image' not in request.files:
        flash("No file part in request.", "error")
        return redirect(url_for('student_detail', student_id=student_id))

    image_file = request.files['image']

    if image_file.filename == '':
        flash("No file selected.", "error")
        return redirect(url_for('student_detail', student_id=student_id))

    try:
        # -------- Read image bytes ONCE --------
        image_bytes = image_file.read()

        # -------- Create PIL image --------
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        img_np = np.array(pil_img)

        # -------- Face detection --------
        encodings = face_recognition.face_encodings(img_np)

        if not encodings:
            flash("❌ No face detected. Upload a clear photo with one face.", "error")
            return redirect(url_for('student_detail', student_id=student_id))

        if len(encodings) > 1:
            flash("❌ Multiple faces detected. Upload a photo with only one face.", "error")
            return redirect(url_for('student_detail', student_id=student_id))

        # -------- Save encoding --------
        face_encoding = encodings[0].tolist()

        # -------- Upload to Cloudinary --------
        upload_result = cloudinary.uploader.upload(
            image_bytes,
            folder=f"students/{student_id}",
            public_id=f"{student_id}_face",
            overwrite=True,
            resource_type="image"
        )

        image_url = upload_result.get("secure_url")

        # -------- Update MongoDB --------
        students_collection.update_one(
            {"_id": ObjectId(student_id)},
            {
                "$set": {
                    "image_url": image_url,
                    "face_encoding": face_encoding,
                    "updated_at": datetime.utcnow()
                }
            }
        )

        flash("✅ Image uploaded and face reference saved successfully.", "success")

    except UnidentifiedImageError:
        flash("❌ Invalid image file.", "error")

    except Exception as e:
        print("UPLOAD ERROR:", e)
        flash("❌ Failed to process image.", "error")

    return redirect(url_for('student_detail', student_id=student_id))

@app.route('/student_attendance_data')
def student_attendance_data():
    if 'username' not in session:
        return jsonify([])

    username = session['username']
    month = int(request.args.get('month', datetime.now().month))

    # Initialize a dict: week -> day -> 0
    week_day_counts = {w: {day: 0 for day in ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]} for w in range(1,6)}

    records = list(attendance_collection.find({"name": username, "date": {"$exists": True}}))

    for r in records:
        try:
            date_obj = r['date']
            if isinstance(date_obj, str):
                date_obj = datetime.strptime(date_obj, "%Y-%m-%d")
            if date_obj.month != month:
                continue
            week = (date_obj.day - 1) // 7 + 1
            day_name = date_obj.strftime("%a")  # 'Mon', 'Tue', etc.
            week_day_counts[week][day_name] = 1  # Mark as present
        except Exception:
            continue

    # Convert to a list of dicts: week, Mon, Tue, ...
    data = []
    for w in range(1,6):
        entry = {"week": f"Week {w}"}
        entry.update(week_day_counts[w])
        data.append(entry)

    return jsonify(data)


# ----------------- Face Recognition -----------------
@app.route('/recognize', methods=['POST'])
def recognize():
    if 'username' not in session:
        return jsonify({"status": "not_logged_in"}), 403

    username = session['username']
    student = students_collection.find_one({"username": username})
    if not student:
        return jsonify({"status": "not_authorized"}), 403

    reference_encoding = student.get("face_encoding")
    if not reference_encoding:
        return jsonify({"status": "no_reference"}), 400
    reference_encoding = np.array(reference_encoding, dtype=np.float64)

    file = request.files.get("image")
    if not file:
        return jsonify({"status": "no_file"}), 400

    try:
        webcam_pil = Image.open(io.BytesIO(file.read())).convert("RGB")
        webcam_np = np.array(webcam_pil)
        webcam_encodings = face_recognition.face_encodings(webcam_np)

        if not webcam_encodings:
            return jsonify({"status": "no_face"}), 400

        webcam_encoding = webcam_encodings[0]
        distance = face_recognition.face_distance([reference_encoding], webcam_encoding)[0]

        if distance < 0.4:
            mark_attendance(username)
            return jsonify({"status": "success", "name": username, "distance": float(distance)})
        else:
            return jsonify({"status": "not_authorized", "distance": float(distance)})

    except Exception as e:
        print("RECOGNITION ERROR:", e)
        return jsonify({"status": "error"}), 500

# ----------------- Delete / Remove Face -----------------
@app.route('/delete_student/<student_id>', methods=['POST'])
def delete_student(student_id):
    students_collection.delete_one({"_id": ObjectId(student_id)})
    flash("Student deleted successfully.", "success")
    return redirect(url_for('admin_dashboard'))

@app.route('/remove_face/<student_id>', methods=['POST'])
def remove_face(student_id):
    students_collection.update_one({"_id": ObjectId(student_id)}, {"$unset": {"image_url": "", "face_encoding": ""}})
    flash("Student face removed successfully.", "success")
    return redirect(url_for('admin_dashboard'))

# ----------------- Attendance / Download -----------------
@app.route('/attendance_data')
def attendance_data():
    if 'username' not in session:
        return jsonify([])

    month = int(request.args.get('month', datetime.now().month))
    records = list(attendance_collection.find({"date": {"$exists": True}}))

    week_counts = {}
    for r in records:
        if isinstance(r['date'], datetime):
            date_obj = r['date']
        else:
            date_obj = datetime.strptime(r['date'], '%Y-%m-%d')

        if date_obj.month == month:
            week = (date_obj.day - 1) // 7 + 1
            week_counts[week] = week_counts.get(week, 0) + r.get('status', 0)

    data = [{"week": w, "count": week_counts.get(w, 0)} for w in range(1, 6)]
    return jsonify(data)

@app.route('/download')
def download_excel():
    month = int(request.args.get('month', datetime.now().month))
    records = list(attendance_collection.find({"date": {"$exists": True}}))
    df = pd.DataFrame(records)
    if not df.empty:
        df['date'] = df['date'].apply(lambda x: x.strftime('%Y-%m-%d') if isinstance(x, datetime) else x)

    output = io.BytesIO()
    df.to_excel(output, index=False)
    output.seek(0)
    return send_file(output, as_attachment=True, download_name=f'attendance_month_{month}.xlsx', mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

# ----------------- Teacher Routes -----------------
@app.route('/add_teacher', methods=['GET', 'POST'])
def add_teacher():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        subject = request.form.get('subject', '').strip()

        if not name or not subject:
            flash("All fields are required!", "error")
            return redirect(url_for('add_teacher'))

        teachers_collection.insert_one({
            "name": name,
            "subject": subject,
            "created_at": datetime.utcnow()
        })
        flash("Teacher added successfully!", "success")
        return redirect(url_for('add_teacher'))

    return render_template('add_teacher.html')

# ----------------- Face Recognition Page -----------------
@app.route('/recognition')
def recognition_page():
    if 'username' not in session:
        return redirect(url_for('login'))

    username = session['username']
    current_user = students_collection.find_one({"username": username}) or {}
    return render_template('capture_face.html', current_user=current_user)

# ----------------- Run App -----------------
if __name__ == '__main__':
    app.run(debug=True)