# CardSight

[![The CardSight app suggesting a match for a card image](docs/app.png)](https://cardval.streamlit.app)

**Try it:** [cardval.streamlit.app](https://cardval.streamlit.app)

CardSight is a prototype that helps a person identify trading cards from images. Upload a card image and it suggests the five closest matches from an index of Pokémon cards. The person accepts the suggestion or corrects it, so the final decision is always theirs.

Each image is turned into an embedding, a list of 384 numbers, by DINOv2, a pretrained vision model. A small projection head, trained on distorted copies of card scans, then adjusts the embedding so that a poor photo lands closer to its original card. A similarity search returns the best matches.

The model sits inside a small MLOps loop. The dataset is versioned, and training runs are tracked in MLflow. A quality gate blocks any new model that performs clearly worse than the current one. The app logs predictions and human decisions, checks for drift in match scores, and exports corrections that can be used to retrain the model.
