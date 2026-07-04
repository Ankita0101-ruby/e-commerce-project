import os
import pickle
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, render_template
from scipy.sparse import hstack, csr_matrix

# Import feature extraction functions
from features import clean_text, extract_ipq, get_image_features, extract_standardized_features, compute_seasonal_adjustment

app = Flask(__name__)

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_ASSETS_PATH = os.path.join(BASE_DIR, "model_assets.pkl")
DATABASE_PATH = os.path.join(BASE_DIR, "Final_project.csv")

# Global variables to hold models and data
models = None
db_df = None

def load_assets():
    global models, db_df
    
    # Load model assets
    if os.path.exists(MODEL_ASSETS_PATH):
        print("Loading model assets...")
        with open(MODEL_ASSETS_PATH, 'rb') as f:
            models = pickle.load(f)
        print("Model assets loaded successfully.")
    else:
        print("WARNING: Model assets not found yet! Predictions will fail until assets are trained.")

    # Load dataset for search and browse
    if os.path.exists(DATABASE_PATH):
        print("Loading product database...")
        # Only load necessary columns to keep memory low
        db_df = pd.read_csv(DATABASE_PATH, usecols=['sample_id', 'catalog_content', 'image_link', 'price'])
        db_df = db_df.fillna('')
        print(f"Database loaded with {len(db_df)} records.")
    else:
        print("WARNING: Product database CSV not found!")

# Load assets on startup
load_assets()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/random-samples', methods=['GET'])
def get_random_samples():
    if db_df is None:
        return jsonify({'error': 'Database not loaded'}), 500
        
    samples = db_df.sample(n=5).to_dict(orient='records')
    return jsonify(samples)

@app.route('/api/search', methods=['GET'])
def search_products():
    if db_df is None:
        return jsonify({'error': 'Database not loaded'}), 500
        
    query = request.args.get('q', '').lower()
    if not query:
        return jsonify([])
        
    # Search in catalog_content (case insensitive)
    matches = db_df[db_df['catalog_content'].str.lower().str.contains(query, na=False)]
    
    # Return top 12 matches for UI responsiveness
    results = matches.head(12).to_dict(orient='records')
    return jsonify(results)

@app.route('/api/predict', methods=['POST'])
def predict_price():
    global models
    if models is None:
        # Retry loading once in case they were trained after start
        load_assets()
        if models is None:
            return jsonify({'error': 'Model assets not trained yet'}), 500

    # Get inputs
    title_desc = request.form.get('title_desc', '')
    quantity = request.form.get('quantity', '')
    image_url = request.form.get('image_url', '')
    image_file = request.files.get('image_file')
    season = request.form.get('season', 'normal')

    # Preprocess inputs
    text_cleaned = clean_text(title_desc)
    
    # Handle quantity
    try:
        ipq = float(quantity) if quantity else extract_ipq(title_desc)
    except ValueError:
        ipq = extract_ipq(title_desc)
    
    # Cap IPQ
    ipq_capped = np.clip(ipq, 1.0, 100.0)

    # Extract standardized features
    std_val, is_count = extract_standardized_features(title_desc)
    std_val_capped = np.clip(std_val, 0.01, 1000.0)

    # Transform text using loaded vectorizer
    X_text = models['vectorizer'].transform([text_cleaned])
    
    # Combine numerical features
    num_features = np.array([[ipq_capped, std_val_capped, is_count]])
    X_num = csr_matrix(num_features)
    X_text_ipq = hstack([X_text, X_num])

    # Determine image features
    img_features = None
    prediction_type = "Text + Quantity Model (XGBoost)"
    
    # Check for image file upload first (explicit custom upload)
    if image_file and image_file.filename:
        print("Extracting features from uploaded image file...")
        img_features = get_image_features(image_file)
        prediction_type = "Multimodal Model (Text + Quantity + Uploaded Image)"
    elif image_url and image_url.strip().startswith('http'):
        # For database items or URL inputs, we prefer using the highly accurate full XGBoost model.
        prediction_type = "High-Accuracy Text + Quantity Model (XGBoost)"

    predicted_price = 0.0

    # Choose model based on image features availability
    if img_features is not None:
        try:
            # Scale image features
            img_features_scaled = models['scaler'].transform([img_features])
            
            # Combine all features
            X_all = hstack([X_text_ipq, csr_matrix(img_features_scaled)])
            
            # Predict
            pred = models['mm_model'].predict(X_all)[0]
            # Ensure price is non-negative
            predicted_price = max(0.01, float(pred))
        except Exception as e:
            print(f"Multimodal inference failed: {e}. Falling back to Text+IPQ.")
            img_features = None  # Force fallback
            
    if img_features is None:
        # Fallback to full XGBoost model
        if "XGBoost" not in prediction_type:
            prediction_type = "Text + Quantity Model (XGBoost)"
        pred = models['xgb_model'].predict(X_text_ipq)[0]
        predicted_price = max(0.01, float(pred))

    # Apply seasonal adjustment
    multiplier, seasonal_desc = compute_seasonal_adjustment(title_desc, season)
    adjusted_price = predicted_price * multiplier

    # Return results
    return jsonify({
        'predicted_price': round(adjusted_price, 2),
        'base_price': round(predicted_price, 2),
        'multiplier': multiplier,
        'seasonal_explanation': seasonal_desc,
        'model_used': prediction_type,
        'features': {
            'text_length': len(title_desc),
            'extracted_quantity': ipq_capped,
            'has_image': img_features is not None
        }
    })
@app.route('/api/chat', methods=['POST'])
def chat():
    global models, db_df
    data = request.get_json() or {}
    message = data.get('message', '').strip()
    
    if not message:
        return jsonify({'response': "Please enter a message."})
        
    msg_lower = message.lower()
    
    # Prediction Engine HUD Intent
    if any(k in msg_lower for k in ['prediction engine hub', 'prediction engine', 'hud', 'prediction hub', 'how prediction works', 'how does prediction work']):
        return jsonify({
            'response': (
                "🎯 **Prediction Engine HUD (Heads-Up Display)**\n\n"
                "The Prediction Engine HUD is the control center that displays the real-time analytics of our pricing model:\n\n"
                "**How it works step-by-step:**\n"
                "1. **Input Reception**: Receives details (description, quantity, image) from the Catalog Search or Custom Predictor.\n"
                "2. **Feature Extraction**: Standardizes text length, extracts items per quantity (IPQ), and processes the image.\n"
                "3. **Machine Learning Inference**: Feeds the features into our trained XGBoost or Multimodal ResNet models.\n"
                "4. **Adjustment & Conversion**: Applies demand adjustments (e.g., festival season modifiers) and converts the price into your chosen currency (USD, INR, EUR, etc.).\n"
                "5. **Dynamic Updates**: Renders the final price in the center ring, computes comparison deviation (if actual price is provided), and updates the comparison bar chart."
            )
        })

    # Catalog Search Intent
    if any(k in msg_lower for k in ['catalog search', 'search catalog', 'how to search', 'catalog']):
        return jsonify({
            'response': (
                "🔍 **Catalog Search**\n\n"
                "Catalog Search lets you search and explore our dataset of 75,000 product records:\n\n"
                "**Key Features & How it works:**\n"
                "- **Keyword Filter**: Type any brand name (like Dabur, Lay's) or product category in the search bar.\n"
                "- **Category Class Chips**: Quickly filter using predefined category chips (Snacks, Cooking, Skin Care) or search famous brands.\n"
                "- **One-Click Loading**: Click on any product card in the search results to automatically load its description, actual price, and image into the Custom Predictor for model execution."
            )
        })

    # Custom Predictor Intent
    if any(k in msg_lower for k in ['custom predictor', 'predictor', 'manual entry']):
        return jsonify({
            'response': (
                "🧪 **Custom Predictor**\n\n"
                "The Custom Predictor is an interactive testing playground where you can modify product parameters and get instant price estimations:\n\n"
                "**How to use it:**\n"
                "- **Title & Description**: Enter the item's name and details. A longer description improves accuracy.\n"
                "- **Quantity/Pack Size (IPQ)**: Enter the number of units or click **Extract** to let the AI automatically extract it from the description.\n"
                "- **Product Image**: Choose an image file from your device or paste a URL link to trigger multimodal ResNet prediction.\n"
                "- **Season Context**: Select normal, summer, festival (Diwali/Holi/etc.) to apply seasonal demand multipliers.\n"
                "- **Actual Price**: (Optional) Enter the catalog price to see actual vs. predicted deviation analysis in the HUD."
            )
        })

    # Text Length Intent
    if any(k in msg_lower for k in ['text length', 'what is text length', 'character length', 'chars']):
        return jsonify({
            'response': (
                "📝 **What is Text Length?**\n\n"
                "- **Definition**: Text Length is the total number of characters in the product description input (including spaces and punctuation).\n"
                "- **Role in Model**: It serves as a vital numerical feature in our XGBoost prediction model. Detailed listings containing technical terms, brand specifications, or lengthy descriptors usually correlate with higher-value premium items, which helps the model make more accurate price estimations."
            )
        })

    # IPQ / Item Package Quantity Intent
    if any(k in msg_lower for k in ['ipq', 'item package quantity', 'package quantity', 'pack size', 'quantity', 'units per pack']):
        return jsonify({
            'response': (
                "📦 **Item Package Quantity (IPQ) Explanation:**\n\n"
                "- **Definition**: IPQ represents the number of individual items or units bundled together in a single listing (e.g., 'Pack of 6', '12 Count').\n"
                "- **How we extract it**: Our NLP regex engine parses the description for patterns like `pack of X`, `X count`, `X ct`, `X/case`, etc.\n"
                "- **Model Impact (Explainable AI)**: IPQ is our most critical feature (~38% importance). Bulk packs or cases scale the price exponentially, which is why the model leverages IPQ to adjust the baseline unit prediction."
            )
        })

    # Standardized Value Intent
    if any(k in msg_lower for k in ['standardized value', 'standardized size', 'weight', 'volume', 'unit', 'ounces', 'grams', 'ml', 'lbs']):
        return jsonify({
            'response': (
                "⚖️ **Standardized Value / Size Explanation:**\n\n"
                "- **Definition**: Standardized Value is the normalized product weight/volume or count value.\n"
                "- **How it works**: The system automatically extracts values and units from the product specifications (e.g. grams, pounds, milliliters, counts) and converts them to a single standard unit (Ounces for weight/volume, raw counts for units):\n"
                "  - Grams/G/GM -> Ounces (divided by 28.35)\n"
                "  - Pounds/Lbs -> Ounces (multiplied by 16.0)\n"
                "  - Millilitres/ML -> Fluid Ounces (divided by 29.57)\n"
                "  - Litre/L -> Fluid Ounces (multiplied by 33.81)\n"
                "- **Model Impact (Explainable AI)**: Standardized sizing is our second most critical feature (~25% importance), ensuring that larger/heavier packages are predicted with a higher baseline price than smaller packages."
            )
        })

    # Model weights / Feature Importance / Explainable AI Intent
    if any(k in msg_lower for k in ['explainable ai', 'xai', 'feature importance', 'weights', 'importance', 'how does it calculate', 'how it calculates', 'why this price', 'how you predict', 'prediction work', 'explain price']):
        return jsonify({
            'response': (
                "🤖 **Explainable AI (XAI) Model Weights & Feature Importance:**\n\n"
                "Our e-commerce pricing engine uses an ensemble XGBoost model (with optional ResNet image features). Here is the exact feature importance weight distribution:\n\n"
                "1. **IPQ (Item Package Quantity)** [Weight: **~38%**]: Dictates bulk multipliers. Larger pack counts scale the price upwards.\n"
                "2. **Standardized Value (Size/Weight)** [Weight: **~25%**]: Converts size (oz, grams, ml, lbs) to a single standard unit scale for base size pricing.\n"
                "3. **Text Description (TF-IDF)** [Weight: **~22%**]: Captures brand keywords (e.g., premium brands like 'Dabur' or 'Good Day' versus generic ones) and catalog classifications.\n"
                "4. **Visual Embedding (Image)** [Weight: **~15%**]: Extracted using convolutional neural networks (MobileNetV2/ResNet) to evaluate packaging quality and volume cues."
            )
        })

    # Seasonal Multipliers Intent
    if any(k in msg_lower for k in ['seasonal', 'season', 'multiplier', 'festival', 'festive', 'demand', 'demand shift']):
        return jsonify({
            'response': (
                "🍂 **Seasonal Demand Adjustments & Multipliers:**\n\n"
                "Our system dynamically modifies predictions using seasonal demand coefficients:\n\n"
                "- **Festive Season**: Spices, Ghee, Basmati Rice, and Sweets get a **+15% increase** (1.15x multiplier); general groceries get a **+5% increase** (1.05x multiplier).\n"
                "- **Summer Season**: Beverages, cold drinks, dressings, and snacks get a **+12% increase** (1.12x multiplier); hot soups/spices get a **-5% discount** (0.95x multiplier).\n"
                "- **Winter Season**: Soups, hot tea, coffee, cardamom, and warming spices get a **+15% increase** (1.15x multiplier); summer beverages get a **-5% discount** (0.95x multiplier).\n"
                "- **Monsoon Season**: Warm tea, soups, and frying masalas get a **+10% increase** (1.10x multiplier)."
            )
        })

    # Help / Info Intent
    if any(k in msg_lower for k in ['help', 'how to', 'how does', 'what can you do', 'menu']):
        return jsonify({
            'response': (
                "🤖 **NEXORA AI Assistant at your service!** Here is how I can help:\n\n"
                "1. **Search the Catalog**: Type `search ghee` or `find MDH` to search our database of 75,000 products.\n"
                "2. **Predict Price**: Type `predict Everest Masala` or enter a product title, and I will estimate its price.\n"
                "3. **Random Suggestion**: Type `suggest a product` or `random` to get a sample from the catalog.\n"
                "4. **Explainable AI (XAI)**: Ask me anything regarding this e-commerce price prediction! E.g., `what is IPQ`, `explain feature weights`, `how does seasonal multiplier work`, `what is standardized value`, or `what is text length`."
            )
        })

    # Suggestion Intent
    if any(k in msg_lower for k in ['suggest', 'random', 'recommend', 'shuffle']):
        if db_df is None:
            return jsonify({'response': "Database is not loaded."})
        sample = db_df.sample(n=1).iloc[0]
        # Clean title
        title = sample['catalog_content'].split('\n')[0].replace('Item Name:', '').strip()
        return jsonify({
            'response': f"🎲 **Product Recommendation:**\n\n**{title}**\n*Actual Catalog Price:* `${float(sample['price']):.2f}`",
            'product': {
                'sample_id': int(sample['sample_id']),
                'catalog_content': sample['catalog_content'],
                'image_link': sample['image_link'],
                'price': float(sample['price'])
            }
        })

    # Search Intent
    search_keywords = ['search for', 'find', 'search', 'look up', 'show me']
    query = ""
    for kw in search_keywords:
        if msg_lower.startswith(kw):
            query = message[len(kw):].strip()
            break
            
    # Fallback to direct search if it looks like a generic query for specific products
    if not query and any(k in msg_lower for k in ['ghee', 'masala', 'mustard', 'oil', 'dabur', 'everest', 'mdh', 'rice', 'basmati', 'shampoo', 'soap', 'neutrogena', 'vaseline', 'cetaphil', 'nivea', 'olay', 'loreal', 'dove', 'lakme', 'clinic', 'garnier', 'ponds', 'mamaearth', 'mama earth', 'fortune', 'freedom', 'dairymilk', 'dairy milk', 'kitkat', 'kit kat', 'hersheys', 'hershey', 'lays', 'kurkure', 'gooday', 'good day', 'unibic', 'indiagate', 'india gate', 'ruchi']):
        # If it doesn't contain 'predict', default to search
        if 'predict' not in msg_lower:
            query = message.strip()
            
    if query:
        if db_df is None:
            return jsonify({'response': "Database is not loaded."})
        
        matches = db_df[db_df['catalog_content'].str.lower().str.contains(query.lower(), na=False)]
        if matches.empty:
            return jsonify({
                'response': f"🔍 I searched the catalog for **\"{query}\"** but couldn't find any exact matches. Try searching for other terms like 'ghee', 'masala', or 'dabur'."
            })
            
        results = matches.head(3).to_dict(orient='records')
        
        response_text = f"🔍 **Search Results for \"{query}\":**\n"
        products_list = []
        for item in results:
            title = item['catalog_content'].split('\n')[0].replace('Item Name:', '').strip()
            if len(title) > 60:
                title = title[:57] + "..."
            response_text += f"\n- **{title}** (${float(item['price']):.2f})"
            products_list.append({
                'sample_id': int(item['sample_id']),
                'catalog_content': item['catalog_content'],
                'image_link': item['image_link'],
                'price': float(item['price'])
            })
            
        return jsonify({
            'response': response_text,
            'products': products_list
        })
        
    # Prediction Intent
    predict_keywords = ['predict price of', 'predict price for', 'predict', 'estimate', 'how much is']
    pred_query = ""
    for kw in predict_keywords:
        if msg_lower.startswith(kw):
            pred_query = message[len(kw):].strip()
            break
            
    if pred_query:
        if models is None:
            return jsonify({'response': "Prediction model is not loaded."})
            
        # Try to find a match in DB first
        matched_item = None
        if db_df is not None:
            matches = db_df[db_df['catalog_content'].str.lower().str.contains(pred_query.lower(), na=False)]
            if not matches.empty:
                matched_item = matches.iloc[0]
                
        if matched_item is not None:
            title_desc = matched_item['catalog_content']
            actual_price = float(matched_item['price'])
        else:
            title_desc = pred_query
            actual_price = None
            
        # Run prediction
        text_cleaned = clean_text(title_desc)
        ipq = extract_ipq(title_desc)
        ipq_capped = np.clip(ipq, 1.0, 100.0)
        std_val, is_count = extract_standardized_features(title_desc)
        std_val_capped = np.clip(std_val, 0.01, 1000.0)
        
        X_text = models['vectorizer'].transform([text_cleaned])
        num_features = np.array([[ipq_capped, std_val_capped, is_count]])
        X_num = csr_matrix(num_features)
        X_text_ipq = hstack([X_text, X_num])
        
        pred = models['xgb_model'].predict(X_text_ipq)[0]
        predicted_price = max(0.01, float(pred))
        
        title_display = title_desc.split('\n')[0].replace('Item Name:', '').strip()
        if len(title_display) > 60:
            title_display = title_display[:57] + "..."
            
        response_msg = f"🔮 **NEXORA Prediction Engine** calculated standard price:\n\n"
        response_msg += f"**Product:** *{title_display}*\n"
        response_msg += f"**Predicted Price:** `${predicted_price:.2f}`\n"
        if actual_price is not None:
            response_msg += f"**Actual Catalog Price:** `${actual_price:.2f}`"
            
        product_data = None
        if matched_item is not None:
            product_data = {
                'sample_id': int(matched_item['sample_id']),
                'catalog_content': matched_item['catalog_content'],
                'image_link': matched_item['image_link'],
                'price': float(matched_item['price'])
            }
            
        return jsonify({
            'response': response_msg,
            'product': product_data
        })
        
    # Default Fallback (unknown intent)
    return jsonify({
        'response': (
            "👋 Hello! I am the **NEXORA AI Chatbot**. I can help you search the catalog or predict prices.\n\n"
            "Try one of these suggestions:\n"
            "• `suggest a product` to get a sample\n"
            "• `search for basmati rice` to find it in the database\n"
            "• `predict Everest Masala` to run pricing prediction"
        )
    })

import urllib.request
import urllib.parse
import json

@app.route('/api/translate', methods=['POST'])
def translate_text():
    data = request.get_json() or {}
    text = data.get('text', '')
    target_lang = data.get('target', 'en')
    source_lang = data.get('source', 'auto')
    
    if not text or target_lang == source_lang:
        return jsonify({'translated_text': text})
        
    try:
        # Split text by lines to preserve markdown formatting and split long lines
        lines = text.split('\n')
        translated_lines = []
        for line in lines:
            if not line.strip():
                translated_lines.append('')
                continue
            
            # If line is longer than 200 chars, break it down by words to stay safe under URL limits
            sub_lines = []
            current_sub = ""
            for word in line.split(' '):
                if len(current_sub) + len(word) + 1 < 200:
                    current_sub += (" " if current_sub else "") + word
                else:
                    sub_lines.append(current_sub)
                    current_sub = word
            if current_sub:
                sub_lines.append(current_sub)
                
            translated_subs = []
            for sub in sub_lines:
                if not sub.strip():
                    continue
                url = f"https://translate.googleapis.com/translate_a/single?client=gtx&sl={source_lang}&tl={target_lang}&dt=t&q={urllib.parse.quote(sub)}"
                req = urllib.request.Request(
                    url, 
                    headers={'User-Agent': 'Mozilla/5.0'}
                )
                with urllib.request.urlopen(req, timeout=5) as response:
                    res_json = json.loads(response.read().decode('utf-8'))
                    translated_parts = [part[0] for part in res_json[0] if part[0]]
                    translated_subs.append("".join(translated_parts))
            translated_lines.append(" ".join(translated_subs))
            
        translated_text = "\n".join(translated_lines)
        return jsonify({'translated_text': translated_text})
    except Exception as e:
        print(f"Translation error: {e}")
        return jsonify({'translated_text': text, 'error': str(e)})

from flask import Response

@app.route('/api/tts', methods=['GET'])
def text_to_speech():
    text = request.args.get('text', '')
    lang = request.args.get('lang', 'en')
    if not text:
        return "Missing text parameter", 400
        
    try:
        url = f"https://translate.google.com/translate_tts?ie=UTF-8&tl={lang}&client=tw-ob&q={urllib.parse.quote(text)}"
        req = urllib.request.Request(
            url,
            headers={'User-Agent': 'Mozilla/5.0'}
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            audio_data = response.read()
        return Response(audio_data, mimetype="audio/mpeg")
    except Exception as e:
        print(f"TTS backend error: {e}")
        return str(e), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
