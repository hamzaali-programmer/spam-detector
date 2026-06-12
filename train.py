import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import joblib
 
# 1. Data load karo
df = pd.read_csv("sms_spam_dataset.csv")
print("Total messages:", len(df))
print(df["label"].value_counts())
 
# 2. Input (X) aur jawab (y) alag karo
X = df["message"]
y = df["label"]
 
# 3. Data ko train aur test mein baanto (80% seekhne, 20% imtihaan)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
 
# 4. Text ko numbers mein badlo (TF-IDF)
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
 
# 5. Model ko train (seekha) karo
model = MultinomialNB()
model.fit(X_train_vec, y_train)
 
# 6. Test karo ke model kitna sahi hai
predictions = model.predict(X_test_vec)
print("\nAccuracy:", accuracy_score(y_test, predictions))
print(classification_report(y_test, predictions))
 
# 7. Model ko save karo taake baad mein istemal kar sakein
joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("\nModel save ho gaya! (spam_model.pkl)")
