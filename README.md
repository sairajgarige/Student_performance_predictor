# Student Performance Predictor

An AI-powered web application to predict student final grades based on various features.

## Features

- Predict final grade (numeric and letter) using machine learning models
- Input student details: study hours, attendance, assignment score, previous grade
- Built with Streamlit for easy local GUI
- Uses Random Forest Regressor for predictions
- Visualizations for feature importance

## Installation

1. Clone or download the project.
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

3. Train the model (optional, model is already trained):
   ```
   python train.py
   ```

4. Run the application:
   ```
   streamlit run predictor_app.py
   ```

## Project Structure

- `predictor_app.py`: Main Streamlit application
- `train.py`: Script to train and save the model
- `requirements.txt`: Python dependencies
- `data/student_data.csv`: Sample dataset
- `models/`: Saved model and scaler
- `utils/`: Utility modules for preprocessing, training, prediction, visualization

## Usage

1. Open the Streamlit app in your browser.
2. Enter the student details in the input fields.
3. Click "Predict Final Grade" to see the prediction.
4. View feature importance plot.

## Sample Input

- Study Hours: 15.0
- Attendance: 85.0
- Assignment Score: 80.0
- Previous Grade: 75.0

Predicted: ~82.0 (B)