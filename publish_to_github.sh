#!/usr/bin/env bash
# Usage: ./publish_to_github.sh <github-username>
# Requires the GitHub CLI (https://cli.github.com) and `gh auth login` done once.
set -e
USER_NAME="${1:?Usage: ./publish_to_github.sh <github-username>}"
REPO="handwritten-digit-recognition"

git init -b main
git add .
git commit -m "Initial commit: handwritten digit recognition pipeline"

gh repo create "$USER_NAME/$REPO" --public --source=. --remote=origin \
  --description "Handwritten digit recognition pipeline: denoising, binarization, segmentation and HOG-SVM classification (OpenCV, scikit-learn)" \
  --push

gh repo edit "$USER_NAME/$REPO" \
  --add-topic handwritten-digit-recognition --add-topic mnist --add-topic image-processing \
  --add-topic opencv --add-topic svm --add-topic hog-features --add-topic ocr \
  --add-topic computer-vision --add-topic scikit-learn --add-topic python

echo "Done: https://github.com/$USER_NAME/$REPO"
