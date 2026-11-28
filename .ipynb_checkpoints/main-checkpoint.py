from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import numpy as np
import cv2
import tensorflow as tf
import json
from tensorflow.keras.preprocessing import image
import os

app = Flask(__name__)
app.secret_key = 'your_secret_key'


with open("model.json", "r") as json_file:
    loaded_model_json = json_file.read()
loaded_model = tf.keras.models.model_from_json(loaded_model_json)
loaded_model.load_weights("model.h5")


users = {}

@app.route('/', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username in users:
            return "User already exists. Please sign in."
        users[username] = password
        return redirect(url_for('signin'))
    return render_template('signup.html')

@app.route('/signin', methods=['GET', 'POST'])
def signin():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if username in users and users[username] == password:
            session['username'] = username
            return redirect(url_for('home'))
        else:
            return "Invalid credentials. Please try again or sign up."
    return render_template('signin.html')

@app.route('/home')
def home():
    if 'username' not in session:
        return redirect(url_for('signin'))
    return render_template('home.html')

@app.route('/detection', methods=['GET', 'POST'])
def detection():
    if request.method == 'POST':
        image_file = request.files['image']
        image_path = os.path.join('static', image_file.filename)
        image_file.save(image_path)

        # Image preprocessing
        test_image = image.load_img(image_path, target_size=(150, 150))
        test_image_array = image.img_to_array(test_image) / 255.0
        test_image_array = np.expand_dims(test_image_array, axis=0)

        # Predict
        predictions = loaded_model.predict(test_image_array)
        pred_labels = np.argmax(predictions, axis=1)
        class_names = ['forge','real']
        predicted_class = class_names[pred_labels[0]]



    
        
        return render_template('detection.html', predicted_class=predicted_class, image_path=image_path)

    return render_template('detection.html')

if __name__ == '__main__':
    app.run()
