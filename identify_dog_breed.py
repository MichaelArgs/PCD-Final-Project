import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array

# Load pre-trained model
model = load_model("dog_breed_classifier.keras")

# Load the labels (classes) from the model
class_labels = [
    "Labrador Retriever",
    "German Shepherd",
    "Golden Retriever",
    "Bulldog",
    "Beagle",
    "Poodle",
    "Rottweiler",
    "Chihuahua",
    "Dachshund",
    "Boxer",
    "Shih Tzu",
    "Yorkshire Terrier",
    "Doberman",
    "Siberian Husky",
    "Maltese",
    "Saint Bernard",
    "Border Collie",
    "Great Dane",
    "Cocker Spaniel",
    "Havanese",
    "Australian Shepherd",
    "Pembroke Welsh Corgi",
    "Shetland Sheepdog",
    "Pug",
    "Miniature Schnauzer",
    "Akita",
    "Basset Hound",
    "French Bulldog",
    "Pit Bull",
    "Chow Chow",
    "Collie",
    "Boston Terrier",
    "Bulldog",
    "Pekingese",
    "Jack Russell Terrier",
    "Bloodhound",
    "Cairn Terrier",
    "Weimaraner",
    "Bernese Mountain Dog",
    "Newfoundland",
    "English Springer Spaniel",
    "Australian Terrier",
    "Rat Terrier",
    "Airedale Terrier",
    "English Setter",
    "Irish Wolfhound",
    "Keeshond",
    "Old English Sheepdog",
    "American Bulldog",
    "Samoyed",
    "Bolognese",
    "Chinese Shar-Pei",
    "Belgian Malinois",
    "Mastiff",
    "Basenji",
    "English Toy Spaniel",
    "Cocker Spaniel",
    "Lhasa Apso",
    "Norfolk Terrier",
    "Cavalier King Charles Spaniel",
    "West Highland White Terrier",
    "Papillon",
    "Whippet",
    "Italian Greyhound",
    "Brittany Spaniel",
    "Alaskan Malamute",
    "Australian Kelpie",
    "Chinese Crested",
    "American Staffordshire Terrier",
    "Cardigan Welsh Corgi",
    "Chinese Shar Pei",
    "Chesapeake Bay Retriever",
    "Collie",
    "Greater Swiss Mountain Dog",
    "American Cocker Spaniel",
]

# Initialize webcam
cap = cv2.VideoCapture(0)

# Check if the webcam is opened correctly
if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    # Resize the frame to 128x128 to match the input shape of the model
    img = cv2.resize(frame, (128, 128))

    # Convert the frame to an array and preprocess it
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Predict the breed
    prediction = model.predict(img_array)
    pred_class = np.argmax(prediction)

    # Display the prediction on the frame
    label = class_labels[pred_class]
    cv2.putText(
        frame, f"Breed: {label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
    )

    # Show the frame with the prediction
    cv2.imshow("Dog Breed Identification", frame)

    # Break the loop on pressing the 'q' key
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release the webcam and close OpenCV windows
cap.release()
cv2.destroyAllWindows()
