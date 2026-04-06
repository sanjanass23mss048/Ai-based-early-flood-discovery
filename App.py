from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import requests
import os
from functools import lru_cache

app = Flask(__name__)
CORS(app)

# =========================
# LOAD MODEL & ENCODERS
# =========================
try:
    model = joblib.load("model/flood_model.pkl")
    district_encoder = joblib.load("model/district_encoder.pkl")
    area_encoder = joblib.load("model/area_encoder.pkl")
    flood_encoder = joblib.load("model/flood_encoder.pkl")
    print("✅ Models loaded successfully")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    raise

# =========================
# CONFIG
# =========================
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY",)
DEFAULT_AREA = "Residential"

# Area options for frontend
AREA_TYPES = list(area_encoder.classes_)

# =========================
# GET LATITUDE, LONGITUDE & DISTRICT
# =========================
@lru_cache(maxsize=100)
def get_location_details(place):
    """
    Get latitude, longitude, and district for a given place name.
    Results are cached to reduce API calls.
    """
    try:
        print(f"🔍 Looking up location: {place}")
        
        # Step 1: Forward Geocoding
        geo_url = (
            "https://api.openweathermap.org/geo/1.0/direct"
            f"?q={place},IN&limit=1&appid={OPENWEATHER_API_KEY}"
        )

        geo_response = requests.get(geo_url, timeout=10)
        geo_response.raise_for_status()
        geo_data = geo_response.json()

        if not geo_data:
            print(f"❌ Location not found: {place}")
            return {"error": "Location not found", "code": "LOCATION_NOT_FOUND"}

        lat = geo_data[0]["lat"]
        lon = geo_data[0]["lon"]
        print(f"✅ Found coordinates: {lat}, {lon}")

        # Step 2: Reverse Geocoding (Get District from OSM)
        reverse_url = (
            f"https://nominatim.openstreetmap.org/reverse"
            f"?lat={lat}&lon={lon}&format=json"
        )

        reverse_response = requests.get(
            reverse_url,
            headers={"User-Agent": "flood-prediction-app/1.0"},
            timeout=10
        )
        reverse_response.raise_for_status()
        reverse_data = reverse_response.json()

        address = reverse_data.get("address", {})

        # Try to extract district/city
        district = (
            address.get("city")
            or address.get("town")
            or address.get("county")
            or address.get("state_district")
            or address.get("state")
            or place
        )
        
        # Extract specific location (neighborhood, suburb, etc.)
        specific_location = (
            address.get("suburb")
            or address.get("neighbourhood")
            or address.get("hamlet")
            or address.get("residential")
            or address.get("quarter")
        )
        
        # Create display name based on what user searched for
        # If user searched for a specific place (not just city), show "City - Specific Location"
        # If user searched for just the city, show only the city
        user_search_lower = place.lower().strip()
        district_lower = district.lower().strip()
        
        # Check if user searched for the specific location or just the city
        if specific_location and specific_location.lower() in user_search_lower and user_search_lower != district_lower:
            # User searched for specific location like "Saibaba Colony"
            display_name = f"{district} - {specific_location}"
        else:
            # User searched for just city like "Coimbatore"
            display_name = district

        print(f"✅ Detected district: {district}")
        print(f"✅ Specific location: {specific_location}")
        print(f"✅ User searched for: {place}")
        print(f"✅ Display name: {display_name}")

        return {
            "lat": lat,
            "lon": lon,
            "district": district,
            "location_name": display_name,
            "success": True
        }

    except requests.exceptions.Timeout:
        print("⏱️ Request timeout")
        return {"error": "Request timed out. Please try again.", "code": "TIMEOUT"}
    except requests.exceptions.RequestException as e:
        print(f"🌐 Network error: {e}")
        return {"error": f"Network error: {str(e)}", "code": "NETWORK_ERROR"}
    except Exception as e:
        print(f"❌ Location error: {e}")
        return {"error": "Failed to fetch location details", "code": "UNKNOWN_ERROR"}


# =========================
# GET WEATHER DATA
# =========================
@lru_cache(maxsize=100)
def get_weather_cached(lat_lon_tuple):
    """Cached version of weather fetching"""
    lat, lon = lat_lon_tuple
    return get_weather(lat, lon)


def get_weather(lat, lon):
    """
    Fetch current weather data from OpenWeather API
    """
    try:
        print(f"🌤️ Fetching weather for: {lat}, {lon}")
        
        url = (
            "https://api.openweathermap.org/data/2.5/weather"
            f"?lat={lat}&lon={lon}&appid={OPENWEATHER_API_KEY}&units=metric"
        )

        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()

        temperature = data["main"]["temp"]
        humidity = data["main"]["humidity"]
        rainfall = data.get("rain", {}).get("1h", 0)

        print(f"✅ Weather: {temperature}°C, {humidity}% humidity, {rainfall}mm rain")

        return {
            "temperature": temperature,
            "humidity": humidity,
            "rainfall": rainfall,
            "success": True
        }

    except requests.exceptions.Timeout:
        print("⏱️ Weather request timeout")
        return {"error": "Weather service timeout", "code": "TIMEOUT"}
    except requests.exceptions.RequestException as e:
        print(f"🌐 Weather API error: {e}")
        return {"error": f"Weather API error: {str(e)}", "code": "API_ERROR"}
    except Exception as e:
        print(f"❌ Weather error: {e}")
        return {"error": "Failed to fetch weather data", "code": "UNKNOWN_ERROR"}


# =========================
# PREDICTION API
# =========================
@app.route("/predict", methods=["POST"])
def predict():
    """
    Main prediction endpoint
    """
    try:
        print("\n" + "="*50)
        print("📥 New prediction request")
        
        data = request.get_json()
        print(f"📦 Received data: {data}")
        
        if not data:
            print("❌ No JSON data received")
            return jsonify({"error": "Invalid request body", "code": "INVALID_REQUEST"}), 400

        place = data.get("district", "").strip()
        area_type = data.get("area", DEFAULT_AREA).strip()

        print(f"📍 Place: {place}")
        print(f"🏘️ Area type: {area_type}")

        # Validation - be more lenient
        if not place:
            print("❌ Missing location")
            return jsonify({"error": "Location name is required", "code": "MISSING_LOCATION"}), 400

        if len(place) < 2:
            print("❌ Location too short")
            return jsonify({"error": "Location name too short (minimum 2 characters)", "code": "INVALID_LOCATION"}), 400

        # 1️⃣ Get location details
        print("Step 1: Getting location details...")
        location_result = get_location_details(place)
        
        if "error" in location_result:
            print(f"❌ Location error: {location_result['error']}")
            return jsonify({
                "error": location_result["error"],
                "code": location_result["code"]
            }), 400

        lat = location_result["lat"]
        lon = location_result["lon"]
        detected_district = location_result["district"]
        location_name = location_result.get("location_name", detected_district)

        # 2️⃣ Get weather
        print("Step 2: Getting weather data...")
        weather_result = get_weather_cached((lat, lon))
        
        if "error" in weather_result:
            print(f"❌ Weather error: {weather_result['error']}")
            return jsonify({
                "error": weather_result["error"],
                "code": weather_result["code"]
            }), 500

        temperature = weather_result["temperature"]
        humidity = weather_result["humidity"]
        rainfall = weather_result["rainfall"]

        # 3️⃣ Encode district safely
        print("Step 3: Encoding district...")
        if detected_district in district_encoder.classes_:
            district_enc = district_encoder.transform([detected_district])[0]
            print(f"✅ District encoded: {detected_district} -> {district_enc}")
        else:
            print(f"⚠️ Warning: District '{detected_district}' not in training data, using fallback")
            district_enc = 0  # fallback

        # 4️⃣ Encode area type
        print("Step 4: Encoding area type...")
        if area_type in area_encoder.classes_:
            area_enc = area_encoder.transform([area_type])[0]
            print(f"✅ Area encoded: {area_type} -> {area_enc}")
        else:
            print(f"⚠️ Warning: Area type '{area_type}' not recognized, using default")
            area_enc = area_encoder.transform([DEFAULT_AREA])[0]

        # 5️⃣ Prepare model input
        print("Step 5: Preparing model input...")
        X = np.array([[
            district_enc,
            area_enc,
            rainfall,
            temperature,
            humidity,
            lat,
            lon
        ]])
        print(f"📊 Model input: {X}")

        # 6️⃣ Predict
        print("Step 6: Making prediction...")
        prediction = model.predict(X)
        flood_level = flood_encoder.inverse_transform(prediction)[0]
        print(f"🎯 Prediction: {flood_level}")

        # 7️⃣ Return result
        result = {
            "district": detected_district,
            "location_name": location_name,
            "area": area_type,
            "temperature": round(temperature, 2),
            "humidity": humidity,
            "rainfall": round(rainfall, 2),
            "flood_level": flood_level,
            "lat": lat,
            "lon": lon,
            "success": True
        }
        
        print(f"✅ Success! Returning result: {result}")
        print("="*50 + "\n")
        
        return jsonify(result)

    except Exception as e:
        print(f"❌ Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            "error": "Internal server error",
            "code": "SERVER_ERROR",
            "details": str(e)
        }), 500


# =========================
# HEALTH CHECK
# =========================
@app.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint"""
    return jsonify({"status": "healthy", "version": "1.0"}), 200


# =========================
# GET AREA TYPES
# =========================
@app.route("/area-types", methods=["GET"])
def get_area_types():
    """Return available area types"""
    print(f"📋 Returning area types: {AREA_TYPES}")
    return jsonify({"area_types": AREA_TYPES}), 200


# =========================
# RUN SERVER
# =========================
if __name__ == "__main__":
    print("\n" + "="*50)
    print("🚀 Starting Flood Prediction API Server")
    print("="*50)
    print(f"📍 Available area types: {AREA_TYPES}")
    print(f"🔑 API Key loaded: {'Yes' if OPENWEATHER_API_KEY else 'No'}")
    print("⚠️ Note: Rate limiting is disabled")
    print("="*50 + "\n")
    
    # Use environment variable for debug mode
    debug_mode = os.getenv("FLASK_DEBUG", "False").lower() == "true"
    app.run(debug=debug_mode, host="0.0.0.0", port=5000)
