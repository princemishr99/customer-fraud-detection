import streamlit as st
import pandas as pd
import joblib

# --- Streamlit App Configuration ---
st.set_page_config(page_title="Fraud Detection App (fraudTest.csv)", layout="wide")
st.title("🕵️ Credit Card Fraud Transaction Predictor (Using fraudTest.csv features)")
st.markdown("---")
st.write("### Enter Transaction Details Below:")

# --- Load the PRE-FITTED preprocessor and model ---
# These files must be in the same directory as your app.py
try:
    preprocessor = joblib.load("transaction_preprocessor.pkl")
    model = joblib.load("credit_card_fraud_model.pkl")
    st.sidebar.success("Model and Preprocessor loaded successfully!")
except FileNotFoundError:
    st.error("❌ Error: Model or preprocessor files not found. Make sure 'credit_card_fraud_model.pkl' and 'transaction_preprocessor.pkl' are in the same directory as this app.py file.")
    st.stop()
except Exception as e:
    st.error(f"❌ An unexpected error occurred while loading files: {e}")
    st.stop()

# --- Input Fields (matching the selected fraudTest.csv features) ---
# These input fields directly correspond to the 'final_app_features' defined in your Jupyter Notebook.
col1, col2 = st.columns(2)

with col1:
    merchant_options = [
        'Uber', 'Lyft', 'Starbucks', 'Amazon', 'Walmart', 'Apple', 'Google',
        'CVS Pharmacy', 'Walgreens', 'Chevron', 'Shell', 'Costco', 'Best Buy',
        'Target', 'McDonalds', 'Dominos Pizza', 'Subway', 'Kroger', 'Publix',
        'Home Depot', 'Lowes', 'Netflix', 'Spotify', 'Disney Plus', 'HBO Max',
        'Etsy', 'eBay', 'Facebook', 'Twitter', 'Instagram', 'PayPal',
        'Bank of America', 'Chase', 'Wells Fargo', 'Capital One', 'US Bank',
        'Verizon', 'AT&T', 'T-Mobile', 'Comcast', 'Spectrum', 'GEICO', 'Progressive',
        'State Farm', 'Allstate', 'Exxon', 'BP', 'KFC', 'Burger King', 'Pizza Hut',
        'Taco Bell', 'Chick-fil-A', 'Chipotle', 'Nike', 'Adidas', 'Lululemon',
        'Zappos', 'Sephora', 'Ulta Beauty', 'Nordstrom', 'Macys', 'Kohls',
        'Gap', 'Zara', 'H&M', 'Victoria\'s Secret', 'Bath & Body Works',
        'GameStop', 'Steam', 'Epic Games', 'Microsoft', 'Sony', 'Nintendo',
        'Adobe', 'Salesforce', 'Oracle', 'IBM', 'Intel', 'NVIDIA', 'Qualcomm',
        'Ford', 'GM', 'Toyota', 'Honda', 'Tesla', 'Boeing', 'Lockheed Martin',
        'Northrop Grumman', 'Raytheon', 'SpaceX', 'NASA', 'Delta', 'American Airlines',
        'United Airlines', 'Southwest', 'Alaska Airlines', 'Spirit Airlines',
        'Frontier Airlines', 'Amtrak', 'Greyhound', 'Enterprise Rent-A-Car',
        'Hertz', 'Avis', 'Budget', 'Airbnb', 'Booking.com', 'Expedia', 'Hotels.com',
        'Marriott', 'Hilton', 'Hyatt', 'Four Seasons', 'Dunkin\' Donuts',
        'Starbucks', 'Panera Bread', 'Chipotle', 'Shake Shack', 'In-N-Out Burger',
        'Whataburger', 'Arby\'s', 'Popeyes', 'Carl\'s Jr.', 'Hardee\'s',
        'Panda Express', 'Five Guys', 'Sonic Drive-In', 'Dairy Queen', 'Baskin-Robbins',
        'Cold Stone Creamery', 'Jamba Juice', 'Krispy Kreme', 'Papa John\'s',
        'Little Caesars', 'Domino\'s', 'Pizza Hut' # Just a representative list. Add more if needed from your dataset.
    ]
    merchant = st.selectbox("Merchant Name", merchant_options, help="The name of the merchant involved in the transaction.")

    category_options = [
        'gas_transport', 'food_dining', 'misc_net', 'retail_not_elsewhere_classified',
        'travel', 'health_fitness', 'kids_pets', 'shopping_net',
        'personal_care', 'home', 'entertainment', 'bills', 'grocery_pos',
        'misc_pos', 'shopping_mall', 'housing', 'pharmacy', 'care_services',
        'fast_food', 'leisure', 'education', 'hotel', 'trans_not_elsewhere_classified',
        'utility', 'grocery_online', 'motor_vehicles'
    ]
    category = st.selectbox("Transaction Category", category_options, help="The category of the transaction.")

    gender = st.selectbox("Gender", ['M', 'F'], help="Gender of the cardholder.")
    amt = st.number_input("Transaction Amount ($)", min_value=0.0, value=50.00, format="%.2f", help="Amount of the transaction.")


with col2:
    city_pop = st.number_input("City Population", min_value=0, value=100000, help="Population of the cardholder's city.")
    unix_time = st.number_input("Unix Time (Seconds since Jan 1, 1970)", min_value=0, value=1672531200, help="Timestamp of the transaction in Unix format. (e.g., 1672531200 is Jan 1, 2023 00:00:00 GMT)")
    lat = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=34.05, format="%.4f", help="Latitude of the cardholder's location.")
    long = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=-118.24, format="%.4f", help="Longitude of the cardholder's location.")
    merch_lat = st.number_input("Merchant Latitude", min_value=-90.0, max_value=90.0, value=34.06, format="%.4f", help="Latitude of the merchant's location.")
    merch_long = st.number_input("Merchant Longitude", min_value=-180.0, max_value=180.0, value=-118.25, format="%.4f", help="Longitude of the merchant's location.")


# --- Prediction Button ---
st.markdown("---")
if st.button("🚨 Predict Fraud"):
    # Create a DataFrame from user inputs - Column names MUST EXACTLY MATCH
    # the 'numerical_cols_final' and 'categorical_cols_final' from your Jupyter Notebook's preprocessor.
    input_data = pd.DataFrame([{
        "merchant": merchant,
        "category": category,
        "gender": gender,
        "amt": amt,
        "unix_time": unix_time,
        "lat": lat,
        "long": long,
        "city_pop": city_pop,
        "merch_lat": merch_lat,
        "merch_long": merch_long
    }])

    # Apply preprocessing using the loaded preprocessor
    try:
        processed_input = preprocessor.transform(input_data)
    except Exception as e:
        st.error(f"❌ Preprocessing failed. Please check your inputs. Ensure all fields are filled and match expected types.\n\nError: {e}")
        st.stop()

    # Make prediction
    prediction = model.predict(processed_input)[0]
    confidence_scores = model.predict_proba(processed_input)[0]
    confidence_fraud = confidence_scores[1] * 100
    confidence_normal = confidence_scores[0] * 100

    st.markdown("---")
    st.subheader("Prediction Result:")
    if prediction == 1:
        st.error(f"⚠️ This transaction is predicted to be **FRAUDULENT** with **{confidence_fraud:.2f}% confidence**.")
        st.warning(f"Normal transaction confidence: {confidence_normal:.2f}%")
    else:
        st.success(f"✅ This transaction is predicted to be **LEGITIMATE** with **{confidence_normal:.2f}% confidence**.")
        st.info(f"Fraudulent transaction confidence: {confidence_fraud:.2f}%")

    st.markdown("---")
    st.caption("Disclaimer: This is a predictive model. Always exercise caution with financial transactions.")