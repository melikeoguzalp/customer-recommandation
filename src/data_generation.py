# src/data_generation.py

import pandas as pd
import numpy as np
import os

np.random.seed(42)

# -----------------------------
#  CONFIGURATION
# -----------------------------
RAW_DATA_PATH = "data/raw"
SYNTHETIC_DATA_PATH = "data/synthetic"

os.makedirs(RAW_DATA_PATH, exist_ok=True)
os.makedirs(SYNTHETIC_DATA_PATH, exist_ok=True)

# -----------------------------
# 1) USERS
# -----------------------------
n_users = 1000
segments = ["tech", "parent", "book_lover", "home"]

users = pd.DataFrame({
    "user_id": range(1, n_users + 1),
    "age": np.random.randint(18, 55, n_users),
    "segment": np.random.choice(segments, n_users, p=[0.3, 0.25, 0.25, 0.2])
})

# -----------------------------
# 2) PRODUCTS
# -----------------------------
categories = {
    "tech": ["laptop", "phone", "headphones"],
    "parent": ["toy", "kids_book", "stroller"],
    "book_lover": ["novel", "sci_fi", "history"],
    "home": ["sofa", "lamp", "table"]
}

product_list = []
product_id = 1

for seg, cats in categories.items():
    for cat in cats:
        for _ in range(15):  # her kategoriye 15 ürün
            product_list.append({
                "product_id": product_id,
                "category": cat,
                "base_segment": seg,
                "price": np.random.randint(10, 1000)
            })
            product_id += 1

products = pd.DataFrame(product_list)

# -----------------------------
# 3) EVENTS
# -----------------------------
events = []

for _, user in users.iterrows():
    user_segment = user["segment"]
    
    # segmentin ürünlerini öncelikle görüntüle
    preferred_products = products[products["base_segment"] == user_segment]
    other_products = products[products["base_segment"] != user_segment]
    
    viewed = preferred_products.sample(10)
    random_viewed = other_products.sample(5)
    all_views = pd.concat([viewed, random_viewed])
    
    for _, product in all_views.iterrows():
        dwell_time = np.random.exponential(scale=30)
        added_to_cart = np.random.rand() < 0.4
        purchased = added_to_cart and (np.random.rand() < 0.6)
        wishlist = np.random.rand() < 0.2
        
        events.append({
            "user_id": user["user_id"],
            "product_id": product["product_id"],
            "event_view": 1,
            "dwell_time": dwell_time,
            "added_to_cart": int(added_to_cart),
            "purchased": int(purchased),
            "wishlist": int(wishlist)
        })

events_df = pd.DataFrame(events)

# -----------------------------
# 4) SAVE TO CSV
# -----------------------------
users.to_csv(os.path.join(SYNTHETIC_DATA_PATH, "users.csv"), index=False)
products.to_csv(os.path.join(SYNTHETIC_DATA_PATH, "products.csv"), index=False)
events_df.to_csv(os.path.join(SYNTHETIC_DATA_PATH, "events.csv"), index=False)

print(f"Synthetic data generated and saved in {SYNTHETIC_DATA_PATH}")
print(users.head())
print(products.head())
print(events_df.head())