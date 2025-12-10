import numpy as np
import tensorflow as tf
import pickle
from app.utils import MAX_LENGTH
from app.model import CNN_Encoder, TransformerEncoderLayer, TransformerDecoderLayer, ImageCaptioningModel

# === Lazy-loaded Globals ===
caption_model = None
word2idx = None
idx2word = None

# === Load Model + Tokenizer Once ===
def load_model_and_tokenizer():
    global caption_model, word2idx, idx2word

    if caption_model is not None:
        return  # already loaded

    # Load vocabulary
    vocab = pickle.load(open("vocab_coco.file", "rb"))
    word2idx = tf.keras.layers.StringLookup(vocabulary=vocab, mask_token="")
    idx2word = tf.keras.layers.StringLookup(vocabulary=vocab, mask_token="", invert=True)

    # Model setup
    cnn_model = CNN_Encoder()
    encoder = TransformerEncoderLayer(embed_dim=512, num_heads=8)
    decoder = TransformerDecoderLayer(
        vocab_size=len(vocab),
        embed_dim=512,
        units=512,
        num_heads=8,
        max_length=MAX_LENGTH
    )

    # Build model
    caption_model_instance = ImageCaptioningModel(cnn_model, encoder, decoder)
    caption_model_instance.compile(
        optimizer='adam',
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False)
    )

    # Dummy call to build model variables before loading HDF5 weights
    dummy_img = tf.random.uniform((1, 299, 299, 3))
    dummy_caption = tf.random.uniform((1, MAX_LENGTH), maxval=len(vocab), dtype=tf.int32)
    _ = caption_model_instance((dummy_img, dummy_caption), training=False)

    # Load weights
    caption_model_instance.load_weights("finalmodel_weights_clean.h5")

    # Set globally
    caption_model = caption_model_instance


# === Image Preprocessing ===
def load_image(image_path: str):
    img = tf.io.read_file(image_path)
    img = tf.io.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, (299, 299))
    img = tf.keras.applications.inception_v3.preprocess_input(img)
    return tf.expand_dims(img, axis=0)


# === Caption Generation ===
def generate_caption(image_path: str) -> str:
    load_model_and_tokenizer()

    img = load_image(image_path)
    img_embed = caption_model.cnn_model(img)
    img_encoded = caption_model.encoder(img_embed, training=False)

    y_inp = ['[start]']
    for i in range(MAX_LENGTH - 1):
        tokens = tf.constant([y_inp])  # shape (1, current_length)
        tokenized = word2idx(tokens)
        mask = tf.cast(tokenized != 0, tf.int32)

        preds = caption_model.decoder(tokenized, img_encoded, training=False, mask=mask)
        pred_idx = tf.argmax(preds[:, -1, :], axis=-1).numpy()[0]
        pred_word = idx2word(pred_idx).numpy().decode("utf-8")

        if pred_word == "[end]":
            break

        y_inp.append(pred_word)

    return " ".join(y_inp[1:])  # remove [start]
