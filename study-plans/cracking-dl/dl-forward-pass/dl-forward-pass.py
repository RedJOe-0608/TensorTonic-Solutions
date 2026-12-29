import numpy as np

def forward_pass(x: list, weights: list, biases: list) -> dict:
    """
    Returns all activations and pre-activations.
    """
    x = np.asarray(x, dtype=np.float64)
    
    pre_activations = []
    activations = []
    activations.append(x)
    n_layers = len(weights)
 
    for i, (layer_weights, layer_bias) in enumerate(zip(weights, biases)):
        layer_weights = np.asarray(layer_weights, dtype=np.float64)
        layer_bias = np.asarray(layer_bias, dtype=np.float64)
        
        z = np.dot(x, layer_weights.T) + layer_bias
        
        pre_activations.append(z)

        # Apply relu to all layers except the final layer
        x = np.maximum(0, z) if i < n_layers - 1 else z
        activations.append(x)

    return {'activations': activations, 'pre_activations': pre_activations}
        
        
