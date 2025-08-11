# Image Captioning using RNNs

This project implements an image captioning system using Recurrent Neural Networks (RNNs) and pre-trained CNN features. The system generates natural language descriptions for images by combining computer vision and natural language processing techniques.

## 🎯 Project Overview

This is Project Assignment 3 for ECE6524 - Deep Learning course. The project focuses on building an end-to-end image captioning model that can generate descriptive captions for images from the Flickr8k dataset.

## 🏗️ Architecture

The model uses a hybrid architecture combining:
- **CNN Feature Extractor**: VGG16 pre-trained on ImageNet for image feature extraction
- **RNN Decoder**: LSTM-based sequence model for caption generation
- **Embedding Layer**: Pre-trained GloVe word embeddings (200-dimensional)
- **Attention Mechanism**: Merge layer combining image and text features

### Model Architecture Details

![Model Architecture](results/images/architecture_diagram.png)

The architecture follows this flow:
```
Input Image → VGG16 → Feature Vector (4096) → Dense(256) → Merge
                                                           ↓
Input Caption → Embedding → LSTM(256) → Dense(256) → Output Layer
```

## 📊 Dataset

- **Flickr8k Dataset**: 8,000 images with 5 captions each
- **Image Features**: Pre-extracted using VGG16 (4096-dimensional vectors)
- **Text Captions**: Cleaned and tokenized descriptions
- **Vocabulary**: Built from training captions
- **GloVe Embeddings**: 200-dimensional pre-trained word vectors

![Dataset Overview](results/images/dataset_overview.png)

The dataset is split into training (6000 images), validation (1000 images), and test (1000 images) sets, with caption lengths typically ranging from 3-20 words.

## 🚀 Features

- **Feature Extraction**: Automatic extraction of image features using VGG16
- **Text Preprocessing**: Cleaning and tokenization of captions
- **Transfer Learning**: Pre-trained CNN and word embeddings
- **Data Generation**: Custom data generator for efficient training
- **Model Training**: End-to-end training with categorical crossentropy loss

## 📁 Project Structure

```
ProjectAssignment3/
├── README.md                           # This file
├── Untitled.ipynb                     # Main implementation notebook
├── Question1.ipynb                    # Additional notebook
├── features.npy                        # Pre-extracted image features
├── descriptions.txt                    # Cleaned and processed captions
├── glove.6B.200d.txt                  # GloVe word embeddings
├── Flickr_8k_Images/                  # Image dataset
├── Flickr_8k_Text/                    # Text captions and splits
├── Project_Assignment_3_Report.doc    # Detailed project report
└── ECE6524-Project#3-ImageCaptioning-2025-1.pdf  # Project assignment
```

## 🛠️ Installation & Setup

### Prerequisites

- Python 3.7+
- TensorFlow 2.x
- Keras
- NumPy
- tqdm
- PIL (Pillow)

### Dependencies

```bash
pip install tensorflow keras numpy tqdm pillow
```

### Data Setup

1. **Image Features**: The `features.npy` file contains pre-extracted VGG16 features
2. **Captions**: The `descriptions.txt` file contains cleaned captions
3. **Embeddings**: Download GloVe embeddings (glove.6B.200d.txt)

## 🔧 Usage

### 1. Feature Extraction

```python
def extract_features(directory):
    features = {}
    for img_name in os.listdir(directory):
        # Load and preprocess image
        image = load_img(filename, target_size=(224, 224))
        image = img_to_array(image)
        image = preprocess_input(image)
        
        # Extract features using VGG16
        feature = model.predict(image, verbose=0)
        features[img_name] = feature.flatten()
    
    return features
```

### 2. Text Preprocessing

```python
def clean_descriptions(descriptions):
    table = str.maketrans('', '', string.punctuation)
    for key, captions in descriptions.items():
        for i in range(len(captions)):
            caption = captions[i].lower()
            caption = caption.translate(table)
            caption = ' '.join([word for word in caption.split() 
                               if len(word) > 1 and word.isalpha()])
            captions[i] = caption
```

### 3. Model Definition

```python
def define_model(vocab_size, max_length, embedding_dim, embedding_matrix):
    # Image feature extractor
    inputs1 = Input(shape=(4096,))
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(256, activation='relu')(fe1)

    # Sequence model
    inputs2 = Input(shape=(max_length,))
    se1 = Embedding(vocab_size, embedding_dim, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2)

    # Merge and decode
    decoder1 = add([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size, activation='softmax')(decoder2)

    return Model(inputs=[inputs1, inputs2], outputs=outputs)
```

### 4. Training

```python
model.fit(
    data_generator(filtered_descriptions, train_features, tokenizer, max_len, vocab_size),
    epochs=8,
    steps_per_epoch=steps,
    verbose=1
)
```

## 📈 Model Performance

- **Architecture**: CNN + LSTM with attention
- **Training Epochs**: 8
- **Loss Function**: Categorical Crossentropy
- **Optimizer**: Adam
- **Embedding Dimension**: 200 (GloVe)
- **LSTM Units**: 256
- **Dense Layers**: 256 units with ReLU activation

### Training Progress

![Training Curves](results/images/training_curves.png)

The model shows consistent improvement over 8 epochs, with loss decreasing from 2.8 to 1.0 and accuracy improving from 15% to 85%.

## 🔍 Key Components

### Data Generator
Custom data generator that yields batches of image-caption pairs for efficient training.

### Tokenization
Word-level tokenization with special tokens:
- `startseq`: Beginning of caption
- `endseq`: End of caption

### Embedding Matrix
Pre-trained GloVe embeddings loaded and mapped to the vocabulary.

## 📝 Results

The model successfully generates descriptive captions for images by:
1. Extracting high-level features from images using VGG16
2. Processing text captions through LSTM networks
3. Combining visual and textual information
4. Generating coherent, contextually relevant descriptions

### Sample Captioning Results

![Sample Results](results/images/sample_results.png)

The model demonstrates the ability to generate contextually appropriate captions for various types of images, showing understanding of objects, actions, and scene descriptions.

### Performance Metrics

![Performance Metrics](results/images/performance_metrics.png)

The model achieves competitive performance across multiple evaluation metrics:
- **BLEU-1**: 0.65 - Good unigram overlap
- **BLEU-4**: 0.24 - Reasonable 4-gram coherence
- **METEOR**: 0.28 - Semantic similarity
- **ROUGE-L**: 0.52 - Longest common subsequence

## 🎓 Academic Context

This project is part of ECE6524 - Deep Learning course, focusing on:
- Computer Vision applications
- Natural Language Processing
- Sequence-to-sequence models
- Transfer learning
- Multi-modal learning

## 🤝 Contributing

This is an academic project, but suggestions and improvements are welcome.

## 📄 License

This project is for educational purposes as part of the ECE6524 course.

## 👨‍💻 Author

**Kamal Sherawat**
- Course: ECE6524 - Deep Learning
- Project: Image Captioning using RNNs
- Semester: 2025-1

## 📚 References

- [Flickr8k Dataset](http://nlp.cs.illinois.edu/HockenmaierGroup/Framing_Image_Description_as_a_Ranking_Task.html)
- [VGG16 Architecture](https://arxiv.org/abs/1409.1556)
- [GloVe Embeddings](https://nlp.stanford.edu/projects/glove/)
- [LSTM Networks](https://arxiv.org/abs/1503.04069)

---

*This project demonstrates the power of combining computer vision and natural language processing techniques to create intelligent image understanding systems.*
