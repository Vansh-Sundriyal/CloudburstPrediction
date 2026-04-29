import os 

DEBUG = True
SECRET_KEY = "super_secret_key"

# OpenWeather API (free plan)
WEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
WEATHER_BASE_URL = "https://api.openweathermap.org/data/2.5/weather"

# District coordinates (13)
DISTRICT_COORDS = {
    "Almora": (29.597, 79.659),
    "Bageshwar": (29.839, 79.771),
    "Chamoli": (30.410, 79.350),
    "Champawat": (29.336, 80.091),
    "Dehradun": (30.316, 78.032),
    "Haridwar": (29.945, 78.164),
    "Nainital": (29.380, 79.463),
    "Pauri Garhwal": (30.152, 78.774),
    "Pithoragarh": (29.585, 80.218),
    "Rudraprayag": (30.284, 78.984),
    "Tehri Garhwal": (30.378, 78.480),
    "Udham Singh Nagar": (28.984, 79.397),
    "Uttarkashi": (30.729, 78.443)
}

# Add this to config.py
OPENMETEO_BASE_URL = "https://api.open-meteo.com/v1/forecast"
