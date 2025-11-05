import spacy 
from sklearn.feature_extraction.text import CountVectorizer 
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
import tkinter as tk 
from tkinter import messagebox
nlp = spacy.load("en_core_web_sm")
data=[]
with open("SMSSpamCollection","r",encoding="utf-8") as f :
    for line in f :
        label,message=line.split("\t",1)
        doc=nlp(message)
        tokens=[token.lemma_.lower() for token in doc if not token.is_stop and not token.is_punct]
        data.append((label," ".join(tokens)))

x=[message for label,message in data]
y=[label for label,message in data]

vectorizer=CountVectorizer()
x_vectorizer=vectorizer.fit_transform(x)

x_train,x_test,y_train,y_test=train_test_split(x_vectorizer,y,test_size=0.2,random_state=42)
model=MultinomialNB()
model.fit(x_train,y_train)

y_pred=model.predict(x_test)
print(classification_report(y_test,y_pred))

#part GUI 
def open_window():
    def classify_message():
        user_message = text_entry_to_message.get("1.0", tk.END).strip()
        if not user_message:
            messagebox.showwarning("Error", "Please write a message")
            return

        doc = nlp(user_message)
        tokens = [token.lemma_.lower() for token in doc if not token.is_stop and not token.is_punct]
        process_message = " ".join(tokens)
        vector = vectorizer.transform([process_message])
        prediction = model.predict(vector)[0]

        if prediction == "ham":
            result_label.config(text="Normal Message", fg="green")
        else:
            result_label.config(text="Spam Message", fg="red")

    window = tk.Tk()
    window.title("Spam or Normal")
    window.config(bg="white")
    window.geometry("400x400")

    label = tk.Label(window, text="Write your message:", bg="white", fg="black", font=("Arial", 12))
    label.pack(pady=10)

    text_entry_to_message = tk.Text(window, height=5, width=50, font=("Arial", 12))
    text_entry_to_message.pack(pady=10)

    predict_button = tk.Button(window, text="Check", command=classify_message, bg="#4CAF50", fg="white", font=("Arial", 12))
    predict_button.pack(pady=10)

    result_label = tk.Label(window, text="", bg="white", font=("Arial", 14))
    result_label.pack(pady=10)

    window.mainloop()
open_window()