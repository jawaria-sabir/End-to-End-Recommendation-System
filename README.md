# 🎬 CineRec — Hybrid Movie Recommendation System

A production-style **Netflix/Amazon-inspired recommendation engine** combining collaborative filtering, deep learning, and content-based methods with a full-stack web interface and REST API.

---

## 🚀 Key Highlights

- 🎯 Hybrid recommendation engine (ALS + SVD + NCF + Content-Based)
- ⚡ Fast training (~3 seconds on CPU)
- 🧠 Handles cold-start problem effectively
- 🌐 Full-stack system with REST API + interactive frontend
- 🐳 Dockerized for deployment (local + AWS EC2)

---

## 🖼 Demo
<img width="1083" height="491" alt="r1" src="https://github.com/user-attachments/assets/5a7b673f-9ce1-4fbb-b789-2c22c27bce24" />
<img width="924" height="481" alt="r2" src="https://github.com/user-attachments/assets/cba38b37-2ef5-45e7-976f-705a86967b81" />
<img width="1348" height="593" alt="r3" src="https://github.com/user-attachments/assets/a4d67dba-73b2-42b2-8992-aa2febab4538" />
<img width="1346" height="544" alt="r4" src="https://github.com/user-attachments/assets/4b6096c6-17d0-4b87-b234-a710243e25d3" />
<img width="1334" height="541" alt="r5" src="https://github.com/user-attachments/assets/3289a335-21be-42b9-845a-e5dff3210d8e" />
---

## 🛠 Tech Stack

- Python (NumPy, Pandas, Scikit-learn, SciPy)
- Flask (REST API)
- JavaScript, HTML, CSS (Frontend SPA)
- SQLite / CSV-based dataset
- Docker (Deployment)

---

## 🧠 System Architecture

Hybrid Ensemble:

- 35% ALS (Collaborative Filtering)
- 30% SVD (Matrix Factorization)
- 20% Neural Collaborative Filtering (NeuMF)
- 15% Content-Based Filtering

This combination improves:
- Accuracy  
- Diversity  
- Cold-start handling  

---

## ⚙️ Models Used

### 1. ALS (Alternating Least Squares)
- Learns latent user-item interactions
- Works well with implicit feedback

### 2. SVD
- Fast dimensionality reduction
- Strong baseline recommender

### 3. Neural CF (NeuMF)
- Captures non-linear relationships
- Uses embeddings + MLP

### 4. Content-Based Filtering
- Uses TF-IDF + cosine similarity
- Solves cold-start problem

---

## 📊 Dataset

- 500 users  
- 80 movies  
- ~18,000 ratings  
- Synthetic MovieLens-style dataset  

---

## 📈 Results

- Fast training (~3 seconds CPU)
- Real-time recommendations via API
- Improved recommendation diversity using hybrid model

*(Add metrics later if possible: RMSE, Precision@K)*

---

## 🔌 API Endpoints

- `/api/recommend/{user_id}` → Get recommendations  
- `/api/similar/{item_id}` → Similar items  
- `/api/trending` → Popular content  
- `/api/train` → Retrain models  

---

## ▶️ Installation

```bash
pip install flask numpy pandas scipy scikit-learn
python backend/app.py
Visit: http://localhost:5000

Login: admin / admin123

🐳 Docker Deployment
cd docker
docker-compose up --build
📂 Project Structure
backend/     → ML models + API  
frontend/    → UI (SPA)  
docker/      → Deployment setup  
data/        → Dataset + trained models  
## 💼 Resume Highlights

- Built hybrid recommendation system combining ALS, SVD, Neural CF, and content-based filtering  
- Designed REST API with 10+ endpoints for real-time recommendations  
- Developed full-stack web interface for user interaction and analytics  
- Implemented Docker-based deployment for scalable hosting  
