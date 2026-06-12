import joblib
 
# Save kiya hua model aur vectorizer wapas load karo
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
 
print("SMS Spam Detector tayar hai!")
print("(Band karne ke liye 'exit' likhein)\n")
 
while True:
    msg = input("Message likhein: ")
    if msg.lower() == "exit":
        break
    # message ko numbers mein badlo, phir prediction lo
    vec = vectorizer.transform([msg])
    result = model.predict(vec)[0]
    if result == "spam":
        print(">>> Ye SPAM / SCAM lag raha hai! Hoshiyar rahein.\n")
    else:
        print(">>> Ye message SAFE lag raha hai.\n")
