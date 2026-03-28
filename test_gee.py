import os
import sys
import numpy as np

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from pipeline.data_fetch import fetch_satellite_image

bbox = {
    'min_lat': 28.5,
    'max_lat': 28.6,
    'min_lon': 77.1,
    'max_lon': 77.2
}

try:
    print("Testing fetch...")
    image, meta = fetch_satellite_image(bbox, "2023-01-01", "2023-12-31", use_cache=False)
    print("Shape:", image.shape)
    print("Dtype:", image.dtype)
    print("Min:", np.nanmin(image))
    print("Max:", np.nanmax(image))
    print("Mean:", np.nanmean(image))
    print("NaN count:", np.isnan(image).sum())
    
    # Check percentile stretching manually
    out = image.copy()
    for c in range(min(out.shape[2], 3)):
        ch = out[:, :, c]
        p2 = np.nanpercentile(ch, 2)
        p98 = np.nanpercentile(ch, 98)
        if p98 - p2 > 1e-6:
            out[:, :, c] = (ch - p2) / (p98 - p2)
        elif np.nanmax(ch) > 0:
            out[:, :, c] = ch / np.nanmax(ch)
            
    out = np.clip(out, 0, 1)
    print("Stretched Min:", np.nanmin(out))
    print("Stretched Max:", np.nanmax(out))
    print("Stretched Mean:", np.nanmean(out))

except Exception as e:
    print("Error:", e)
