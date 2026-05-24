import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

try:
    stop_words = stopwords.words('english')
except LookupError:
    stop_words = []
    print("Warning: NLTK stopwords are not available. Ensure stopwords are downloaded in your local environment.")


training_data = pd.DataFrame({
    'label': [
        'ham', 'ham', 'ham', 'ham', 'ham', 'ham', 'ham', 'ham', 
        'ham', 'ham', 'ham', 'ham', 'ham', 'ham', 'ham', 'ham',
        'ham', 'ham', 'ham', 'ham', 'spam', 'spam', 'spam', 'spam',
        'spam', 'spam', 'spam', 'spam', 'spam', 'spam', 'spam', 'spam',
        'spam', 'spam', 'spam', 'spam', 'spam', 'spam', 'spam', 'spam'
    ],
    'message': [
        
        'Meeting rescheduled to 3 PM tomorrow.',
        'Can you share the report by the end of the day?',
        'Hope you are having a great week!',
        'Please review the attached presentation for the meeting.',
        'See you at the office party on Friday!',
        'Let me know if you need any help with the project.',
        'I’m available for the call at 2 PM.',
        'Looking forward to our lunch meeting.',
        'Don’t forget to submit your expense report.',
        'Could you please share your feedback on the document?',
        'The package will be delivered by 5 PM today.',
        'Are you attending the conference next week?',
        'Can we move the deadline to next Monday?',
        'Thanks for your support on the recent project!',
        'Please let me know if you need any additional details.',
        'Happy birthday! Hope you have a wonderful day.',
        'The files have been uploaded to the shared drive.',
        'Congratulations on your promotion!',
        'Are you free for a quick chat?',
        'Let’s schedule a team meeting for next Thursday.',

        
        'Win a brand-new car by entering this contest now!',
        'Congratulations! You’ve been selected for a free cruise.',
        'Claim your $100 gift card by clicking this link.',
        'Earn money fast with this simple online trick!',
        'Hurry! This exclusive offer expires tonight.',
        'You’re pre-approved for a $10,000 loan. Apply now!',
        'Free samples available! Grab yours today.',
        'Hot singles are waiting for you in your area.',
        'You’ve won a $500 shopping spree. Don’t miss out!',
        'Redeem your reward points before they expire.',
        'Urgent: Verify your account to avoid suspension.',
        'Limited-time deal: 70% off on all items!',
        'Exclusive invitation: Become a millionaire in a week!',
        'Act now to get free tickets to the concert!',
        'Your account has been compromised. Update your details.',
        'Win big with this once-in-a-lifetime opportunity!',
        'Congratulations on winning our sweepstakes!',
        'Don’t wait! Unlock your prize by clicking here.',
        'Exclusive deal: Buy one, get two free!',
        'Special discount just for you! Shop now.'
    ]
})


ps = PorterStemmer()
corpus_train = []
for message in training_data['message']:
    review = re.sub('[^a-zA-Z]', ' ', message)
    review = review.lower()
    review = review.split()
    review = [ps.stem(word) for word in review if not word in stop_words]
    review = ' '.join(review)
    corpus_train.append(review)


cv = CountVectorizer(max_features=4000)
X_train = cv.fit_transform(corpus_train).toarray()
Y_train = training_data['label'].apply(lambda x: 1 if x == 'spam' else 0)


model = MultinomialNB()
model.fit(X_train, Y_train)


data = pd.DataFrame({
    'message': [
        'Hi, how are you doing today?',
        'Win a $1000 cash prize by clicking the link!',
        'Are we still meeting at 3 PM?',
        'You have been selected for a free vacation! Call now.',
        'meet me at 5!!!',
        'you win a lottery!!',
        'I Have Successfully Sent You Borrowed Money ,ThankYou for Your Help',
        'Can you send me the report by tomorrow?',
        'ABC',
        'What is your name?',
        'Click on the link to recieve your award',
        'helloo',
        'Congratulations,You got a price of 30000 click on the link to cliam it',
        'Hello , what is your name'
    ]
})


corpus_test = []
for message in data['message']:
    review = re.sub('[^a-zA-Z]', ' ', message)
    review = review.lower()
    review = review.split()
    review = [ps.stem(word) for word in review if not word in stop_words]
    review = ' '.join(review)
    corpus_test.append(review)


X_test = cv.transform(corpus_test).toarray()


predictions = model.predict(X_test)
data['predicted_label'] = predictions
data['classification'] = data['predicted_label'].apply(lambda x: 'spam' if x == 1 else 'ham')


plt.figure(figsize=(12, 6))
colors = ['red' if label == 1 else 'blue' for label in data['predicted_label']]

bars = plt.bar(range(len(data)), data['predicted_label'], color=colors)


for idx, bar in enumerate(bars):
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height - 0.2,
        data['message'][idx],
        ha='center',
        va='bottom',
        rotation=45,
        fontsize=10,
        wrap=True
    )

plt.xticks(range(len(data)), data['classification'], rotation=0)
plt.yticks([0, 1], ['Ham', 'Spam'])
plt.title("Spam vs Ham Classification")
plt.xlabel("Emails")
plt.ylabel("Classification")
plt.tight_layout()
plt.show()


print("\nDataset with Predictions:")
print(data)
