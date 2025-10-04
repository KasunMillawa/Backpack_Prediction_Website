from flask import Flask, render_template, request
import pickle
import numpy as np
import logging

# Initialize Flask application
app = Flask(__name__)

logging.basicConfig(level=logging.DEBUG)

def prediction(lst):
    filename = 'model/final_xgb_model.pkl'  
    try:
        with open(filename, 'rb') as file:
            model = pickle.load(file)

        # Reshape the input to the correct shape
        lst = np.array(lst).reshape(1, -1)  

        # Make the prediction using the model
        pred_value = model.predict(lst)
        return pred_value
    except Exception as e:
        logging.error(f"Error loading model or making prediction: {e}")
        return [0]  
@app.route('/', methods=['POST', 'GET'])
def index():
    pred_value = 0  

    if request.method == 'POST':
        try:
            # Collect user input from the form
            brand = request.form['brand']
            material = request.form['material']
            size = request.form['size']
            compartments = int(request.form['compartments'])
            laptop_compartment = request.form['laptop_compartment']
            waterproof = request.form['waterproof']
            style = request.form['style']
            color = request.form['color']
            weight_capacity = float(request.form['weight_capacity'])

            # Define categorical feature categories
            brand_list = ['Adidas', 'Jansport', 'Nike', 'Puma', 'Under Armour']
            material_list = ['Canvas', 'Leather', 'Nylon', 'Polyester']
            size_list = ['Large', 'Medium', 'Small']
            style_list = ['Backpack', 'Messenger', 'Tote']
            color_list = ['Black', 'Blue', 'Gray', 'Green', 'Pink', 'Red']

            # Function to encode categorical features
            def encode_feature(lst, value):
                return [1 if item == value else 0 for item in lst]

            # Construct feature list - Ensure exactly 10 features
            feature_list = [
    compartments,  
    weight_capacity,  
    1 if brand == "Adidas" else 0, 
    1 if material == "Canvas" else 0,  
    1 if size == "Large" else 0, 
    1 if style == "Backpack" else 0, 
    1 if color == "Black" else 0,  
    1 if laptop_compartment == "Yes" else 0,  
    1 if waterproof == "Yes" else 0, 
    0  
]

            # Debugging - Ensure feature count is correct
            logging.debug(f"Final Feature List ({len(feature_list)}): {feature_list}")

            # Check feature count before prediction
            if len(feature_list) != 10:
                logging.error(f"Feature shape mismatch: expected 10, got {len(feature_list)}")
                pred_value = "Feature Mismatch Error"
            else:
                pred_value = prediction(feature_list)  
                pred_value = np.round(pred_value[0], 2) 

        except Exception as e:
            logging.error(f"Error processing input: {e}")
            pred_value = "Error: Please check your inputs"

    return render_template('index.html', pred_value=pred_value)

# Run Flask app
if __name__ == '__main__':
    app.run(debug=True)
