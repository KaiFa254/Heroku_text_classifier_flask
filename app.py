# Import necessary libraries
# Flask is the web framework that will create our website's structure and handle requests/responses.
# Think of it as the builder and manager of our web app.
from flask import Flask, request, render_template
# joblib is the tool we use to load our pre-trained machine learning model from the file.
import joblib

# 1. Load your saved model into the computer's memory.
# WHY: The model file ('model.joblib') is like a saved game file on your hard drive.
# To use it (i.e., to make predictions), we need to load it into the computer's active memory (RAM).
# WHEN: This happens as soon as we start the application, before any user visits the website.
# This means the model is ready and waiting, so it can make predictions very quickly when asked.
print("Loading model... Please wait.")
# EXAMPLE: Imagine 'model.joblib' is a saved video game character. `joblib.load` loads that character into the game world so you can play with it.
model = joblib.load("model.joblib")
print("Model loaded successfully!")
# Load the label encoder you saved earlier
label_encoder = joblib.load("label_encoder.joblib")
print("Model and encoder loaded successfully!")


# 2. Create a Flask application instance.
# This is the core of our web app. The variable `app` represents our entire application.
# __name__ is a special Python variable that tells Flask where to look for templates and static files.
# Think of it as giving our web app a name and telling it where it lives on the computer.
app = Flask(__name__)

# 3. Define the route for the homepage.
# A "route" is a URL for our website. This one is for the root URL, which is just "/".
# SCENARIO: When a user types "www.myawesomeapp.com" into their browser, this is the function that will run.
# The `@app.route('/')` line directly above the function is a "decorator." It tells Flask:
# "Hey, if someone visits the main address, run the function right below me."

@app.route('/') # This maps the URL '/' to the function below.
def home():
    # This function's job is simple: show the user a webpage.
    # `render_template` looks inside a folder named 'templates' for a file named 'index.html'.
    # It reads that HTML file, generates a complete web page from it, and sends it back to the user's browser.
    # EXAMPLE: It's like a waiter (the Flask app) going to the kitchen (the 'templates' folder), getting a menu (index.html), 
    # and bringing it to the customer (the user's web browser).
    return render_template('index.html')

# 4. Define the route for handling the prediction.
# This route is different from the homepage. The URL is '/predict'.
# It also specifies that it only accepts 'POST' requests.
# SCENARIO: This is the URL your HTML form "submits" to when the user clicks the "Predict" button.
# The form sends the data (the text the user typed) to this specific address.

@app.route('/predict', methods=['POST']) # Listen for a POST request at the URL '/predict'
def predict():
    # This function runs when the form is submitted.

    # Get the data the user sent from the form.
    # The form in our HTML has an input field with the name `name="user_text"`.
    # `request.form` is a dictionary-like object that holds all the data from the submitted form.
    # We use the key 'user_text' to get the value the user typed into that specific box.
    user_text = request.form['user_text'] # e.g., user_text = "The stock market crashed today."

      # Make prediction using the model
    pred_encoded = model.predict([user_text])  # prediction is numeric (encoded label)

    # Decode back to the original class (e.g., "Positive emotion", "Negative emotion")
    predicted_class = label_encoder.inverse_transform(pred_encoded)[0]

    # Get probability distribution for all classes
    pred_probs = model.predict_proba([user_text])[0]  # array of probabilities


     # Map each class to its probability
    class_probs = dict(zip(label_encoder.classes_, pred_probs * 100))  # convert to %

    # Send prediction + probabilities to template
    # We need to show the result to the user. We'll send them back to a webpage.
    # We will render the same 'index.html' template, but this time we will also send some extra information with it.
    # `prediction_text` and `user_input` are variables we are passing to the HTML template.
    # The template can use these to display the prediction and keep the text the user typed in the box.
    return render_template('index.html',
                           prediction_text=f'Predicted Category: {predicted_class}', # e.g., "Predicted Category: Finance"
                           user_input=user_text,
                           class_probs=class_probs) # e.g., keeps "The stock market crashed today." in the text box

# 5. Run the application.
# This is the command that actually starts the web server and makes the app live.
# `if __name__ == '__main__':` is a common Python idiom. It means:
# "Only run the code below if this script is executed directly (not imported from another script)."
# `app.run(debug=True)` starts the Flask development server.
# `debug=True` is very useful for beginners because:
#   - It automatically restarts the server if you change the code.
#   - It provides a very detailed error page in your browser if something goes wrong, which is great for debugging.
# WARNING: You should never use `debug=True` for a real, public website (production) because it can expose sensitive information. It's only for development on your own computer.
if __name__ == '__main__':
    app.run(debug=True)