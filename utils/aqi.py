import requests

def fetch_aqi_by_city(city, token):
    """Fetch real-time AQI for a given city name via WAQI API."""
    if not token:
        return 100
    url = f"https://api.waqi.info/feed/{city}/?token={token}"
    
    try:
        res = requests.get(url, timeout=5).json()
        if res["status"] == "ok":
            return res["data"]["aqi"]
    except:
        pass
    
    return 100


def fetch_aqi_by_coords(lat, lon, token):
    """Fetch real-time AQI for a coordinate point via WAQI API."""
    if not token:
        return 100
    url = f"https://api.waqi.info/feed/geo:{lat};{lon}/?token={token}"
    
    try:
        res = requests.get(url, timeout=5).json()
        if res["status"] == "ok":
            return res["data"]["aqi"]
    except:
        pass
    
    return 100
