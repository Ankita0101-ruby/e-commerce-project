# NEXORA - Smart Product Pricing Prediction Engine

NEXORA is a state-of-the-art e-commerce pricing intelligence platform. It leverages multimodal machine learning (XGBoost for text/metadata, ResNet for product images, and NLP-based feature extraction) to predict optimal prices for over 75,000 products, complete with an Explainable AI (XAI) chatbot that supports multilingual translations and automated text-to-speech voice synthesis.

---

## 🚀 How to Run NEXORA (Zero Library Installation Required)

You can run this application on any computer (Windows, macOS, or Linux) without installing Python, Flask, PyTorch, XGBoost, or any other library using **Docker**.

### Prerequisites
- Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (free for all platforms).

### Steps to Run
1. Open your terminal or Command Prompt in this folder.
2. Build the Docker container image:
   ```bash
   docker build -t nexora-app .
   ```
3. Run the container:
   ```bash
   docker run -p 5000:5000 nexora-app
   ```
4. Access the application instantly in your browser at:
   👉 **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

---

## 🌐 Deploy to the Cloud for Free (Accessible to Anyone in the World)

To make this application accessible to anyone via a public link without requiring them to run anything on their computer, you can deploy it to one of these free hosting platforms:

### Option A: Hugging Face Spaces (Recommended - 100% Free with Docker Support)
1. Sign up for a free account at [Hugging Face](https://huggingface.co/).
2. Create a new **Space**:
   - Choose any name for your space.
   - Select **Docker** as the SDK.
   - Choose the **Blank** template.
3. Commit and push this codebase to the Hugging Face repository, or upload the files directly using the Hugging Face Web UI:
   - Make sure to upload `app.py`, `features.py`, `templates/`, `static/`, `requirements.txt`, `Dockerfile`, and your trained `model_assets.pkl`.
4. Hugging Face will automatically build and run the Docker container. Once complete, your app will be live and accessible to anyone via a public link (e.g., `https://huggingface.co/spaces/your-username/your-space-name`).

### Option B: Render (Free Tier)
1. Sign up for a free account at [Render](https://render.com/).
2. Create a new **Web Service** and link your GitHub repository.
3. Set the build parameters:
   - **Environment**: `Docker`
   - **Plan**: `Free`
4. Render will automatically build the `Dockerfile` and deploy the service.

---

## 🛠️ Run Locally (For Developers)

If you prefer to run it manually using a local Python environment:

1. Create a virtual environment and activate it:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```
2. Install all required libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python app.py
   ```
4. Open **[http://127.0.0.1:5000](http://127.0.0.1:5000)** in your browser.
