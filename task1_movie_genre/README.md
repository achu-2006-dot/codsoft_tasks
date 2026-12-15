# Movie Genre Classification

A machine learning model that predicts a movie's genre from its plot summary.

## Dataset
IMDb genre classification dataset provided by CodSoft (train_data.txt, test_data.txt, test_data_solution.txt). Not included in this repository because of its size. Place the files in a `data/` folder to run the project.

## Approach
1. Data cleaning: checked missing values (none), removed 128 duplicate plots, standardised genre labels
2. Text cleaning: lowercase, removed HTML tags, links, punctuation and numbers, lemmatization (NLTK), removed words shorter than 3 letters
3. Title added to the plot text as an extra feature
4. TF-IDF (unigrams and bigrams, stop words removed, sublinear TF, 100,000 features)
5. Models compared on an 80/20 validation split: Naive Bayes, Logistic Regression, Linear SVM
6. Linear SVM tuned with 3-fold cross-validation (best C = 0.3) and evaluated on the test set

## Results
| Model | Validation Accuracy |
|-------|---------------------|
| Naive Bayes | 45.03% |
| Logistic Regression | 58.34% |
| Linear SVM | 58.75% |

Tuned Linear SVM (C = 0.3), cross-validation accuracy: 59.92%

**Final test accuracy: 60.69%**

The dataset has 27 genres and is heavily imbalanced. Common genres such as documentary (F1 0.76), drama (0.65), horror (0.66) and western (0.86) are predicted well, while rare genres such as biography and history are predicted poorly because there are very few examples.

## How to run
pip install -r requirements.txt
python movie_genre.py