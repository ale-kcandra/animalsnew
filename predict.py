import numpy as np
from network import MNIST_Neural_Network
from dataset import input_from_picture

CLASS_NAMES = ["elefante_train", "farfalla_train", "mucca_train", "pecora_train", "scoiattolo_train"]

def check(path):
    with np.load("weights.npz") as w:
        net = MNIST_Neural_Network(
            input_nodes=w["w_in"].shape[1],
            hidden_nodes=w["w_in"].shape[0],
            output_nodes=w["w_out"].shape[0],
            learning_rate=0.01,
        )
        net.weights_input_hidden = w["w_in"]
        net.weights_hidden_output = w["w_out"]

    pixels = input_from_picture(path)
    inputs = pixels.reshape(net.input_nodes, 1)

    result = net.query(inputs)
    max_index = int(np.argmax(result))
    max_val = float(result[max_index][0])

    print("это", CLASS_NAMES[max_index])
    print("уверенность:", round(max_val * 100, 2), "%")

if __name__ == "__main__":
    check(r"C:\Users\user\Desktop\нейронки\laba2\test\e831b4082cf1003ed1584d05fb1d4e9fe777ead218ac104497f5c978a4eebdbd_640.jpg")