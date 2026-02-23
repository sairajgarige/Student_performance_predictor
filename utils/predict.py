import numpy as np

def predict_grade(model, scaler, input_data):
    """
    Predict the final grade using the trained model.
    input_data: dict with keys: study_hours, attendance, assignment_score, previous_grade
    """
    # Convert input to array
    features = np.array([[input_data['study_hours'], input_data['attendance'],
                         input_data['assignment_score'], input_data['previous_grade']]])
    # Scale features
    features_scaled = scaler.transform(features)
    # Predict
    prediction = model.predict(features_scaled)
    return prediction[0]

def get_letter_grade(numeric_grade):
    """
    Convert numeric grade to letter grade.
    """
    if numeric_grade >= 90:
        return 'A'
    elif numeric_grade >= 80:
        return 'B'
    elif numeric_grade >= 70:
        return 'C'
    elif numeric_grade >= 60:
        return 'D'
    else:
        return 'F'