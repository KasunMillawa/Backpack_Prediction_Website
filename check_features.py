import pickle

# Load the model
filename = 'model/final_xgb_model.pkl'  # Adjust path if needed
with open(filename, 'rb') as file:
    model = pickle.load(file)

# Check expected number of features
print("Expected Feature Count:", model.get_booster().num_features())
