# CardSight

CardSight is a prototype that helps a person identify trading cards from images. It suggests which Pokémon card is in an image, and the person makes the final call.

**Live app:** https://cardval.streamlit.app

## Find a card

Upload a cropped, roughly straight image of a card, or click **Try a sample card** to test the app without one. CardSight compares the image with 1,500 cards and shows its best suggestion, with the card's name, its set and a match score. The score shows how similar the two images are. It is not the chance of the suggestion being right.

![Best suggestion for a card image, with its match score](docs/img.png)

## See the closest matches

It also gives the next four closest matches, each with its own score. This helps when the same Pokémon appears on several similar cards, because the right printing may be one of the others.

![The next four closest matches](docs/closest.png)

## Accept or correct

The person accepts the suggestion or picks the right card from a searchable list. If the card is not there, they can choose **Not in the list**. Every decision is logged. Uploaded images are never stored, only a hash and an embedding.

![Choosing the right card to correct a suggestion](docs/correct.png)

## Track decisions

Predictions and decisions can be tracked on the **Admin** page. It shows how many cards have been checked, how often people overrode the model, the response time and the match score of each prediction. A drift check raises an alert when recent scores fall below what the model achieved in validation. Corrections can be exported from here to retrain the model.

![Admin page with prediction counts, override rate and match scores](docs/admin.png)

## How it works

DINOv2, a pretrained vision model, turns each image into an embedding, a list of 384 numbers that describes it. A small projection head, trained on distorted copies of card scans, then adjusts the embedding so that a poor photo lands closer to its original card. A similarity search returns the best matches.

On 300 cards kept out of training, the right card came first 99.5% of the time, against 96.5% for DINOv2 alone. These tests used synthetic distortions of card scans, not real phone photos.

The model sits inside a small MLOps loop. The dataset is versioned, and training runs are tracked in MLflow. A quality gate blocks any new model that performs clearly worse than the current one.
