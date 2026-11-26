import numpy as np
from network import MNIST_Neural_Network
import dataset

TRAIN_DIR = r"Animals_recognize-main\animal-dataset\versions\1\animal_dataset_intermediate\train"

def train():
    my_dataset = dataset.AnimalDataset(TRAIN_DIR)
    print("картинок найдено:", len(my_dataset))
    if len(my_dataset) == 0:
        return

    sample_img, _ = my_dataset[0]
    input_size = sample_img.shape[0]
    
    net = MNIST_Neural_Network(
        input_nodes=input_size,
        hidden_nodes=300,       
        output_nodes=len(dataset.CLASS_NAMES),
        learning_rate=0.01,     
    )

    EPOCHS = 10
    indices = np.arange(len(my_dataset))

    for epoch in range(EPOCHS):
        np.random.shuffle(indices)
        correct = 0
        
        for step, idx in enumerate(indices):
            pixels, label = my_dataset[idx]
            inputs = pixels.reshape(input_size, 1)

            # вот эта цель давала 49.3% (0.01 и 0.99)
            target = np.zeros((len(dataset.CLASS_NAMES), 1)) + 0.01
            target[label] = 0.99

            hidden_input = np.dot(net.weights_input_hidden, inputs)
            hidden_output = net.activation_function(hidden_input)
            final_input = np.dot(net.weights_hidden_output, hidden_output)
            final_output = net.activation_function(final_input)

            output_error = target - final_output
            hidden_error = np.dot(net.weights_hidden_output.T, output_error)

            net.weights_hidden_output += net.learning_rate * np.dot(
                output_error * final_output * (1 - final_output), hidden_output.T
            )
            net.weights_input_hidden += net.learning_rate * np.dot(
                hidden_error * hidden_output * (1 - hidden_output), inputs.T
            )

            if np.argmax(final_output) == label:
                correct += 1

            if (step + 1) % 1000 == 0:
                acc = correct / (step + 1) * 100
                print(f"  эпоха {epoch+1}, шаг {step+1}/{len(my_dataset)}, точность: {acc:.1f}%")

        print(f"ЭПОХА {epoch+1}/{EPOCHS} ЗАКОНЧЕНА, точность: {correct/len(my_dataset)*100:.1f}%")

    np.savez("weights.npz", w_in=net.weights_input_hidden, w_out=net.weights_hidden_output)
    print("веса сохранены в weights.npz")

if __name__ == "__main__":
    train()