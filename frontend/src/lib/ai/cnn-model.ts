import * as tf from '@tensorflow/tfjs';

// Type definitions
export type TypeBoard = number[][];

export interface ModelPrediction {
  move: number;          // 0=up, 1=right, 2=down, 3=left
  confidence: number;    // Probability of the selected move (0-1)
  value: number;         // Estimated value of the board state
  policy: number[];      // Full policy distribution [up, right, down, left]
}

export interface ModelLoadResult {
  success: boolean;
  error?: string;
  modelInfo?: {
    inputs: tf.SymbolicTensor[];
    outputs: tf.SymbolicTensor[];
    parameters: number;
  };
}

export enum ModelState {
  UNLOADED = 'unloaded',
  LOADING = 'loading', 
  LOADED = 'loaded',
  ERROR = 'error'
}

/**
 * CNN2048Model class for AI-powered 2048 gameplay
 * 
 * This class handles loading a trained TensorFlow.js model and performing
 * inference to predict optimal moves for 2048 game boards.
 */
export class CNN2048Model {
  private model: tf.LayersModel | null = null;
  private state: ModelState = ModelState.UNLOADED;
  private errorMessage: string | null = null;

  /**
   * Get the current state of the model
   */
  public getState(): ModelState {
    return this.state;
  }

  /**
   * Get the last error message if any
   */
  public getError(): string | null {
    return this.errorMessage;
  }

  /**
   * Check if the model is ready for predictions
   */
  public isReady(): boolean {
    return this.state === ModelState.LOADED && this.model !== null;
  }

  /**
   * Load the TensorFlow.js model from the public directory
   * 
   * @param modelPath - Path to the model.json file (default: '/model/model.json')
   * @returns Promise resolving to load result with success/error information
   */
  public async loadModel(modelPath: string = '/model/model.json'): Promise<ModelLoadResult> {
    this.state = ModelState.LOADING;
    this.errorMessage = null;

    try {
      console.log(`🤖 Loading AI model from: ${modelPath}`);
      
      // Load the model
      this.model = await tf.loadLayersModel(modelPath);
      
      // Validate model architecture
      const modelInfo = this.validateModelArchitecture();
      if (!modelInfo.success) {
        throw new Error(modelInfo.error || 'Model validation failed');
      }

      this.state = ModelState.LOADED;
      console.log('✅ AI model loaded successfully');
      
      return {
        success: true,
        modelInfo: {
          inputs: this.model.inputs,
          outputs: this.model.outputs,
          parameters: this.model.countParams()
        }
      };

    } catch (error) {
      this.state = ModelState.ERROR;
      this.errorMessage = error instanceof Error ? error.message : 'Unknown error loading model';
      
      console.error('❌ Failed to load AI model:', this.errorMessage);
      
      return {
        success: false,
        error: this.errorMessage
      };
    }
  }

  /**
   * Validate that the loaded model has the expected architecture
   * 
   * @returns Validation result with success/error information
   */
  private validateModelArchitecture(): { success: boolean; error?: string } {
    if (!this.model) {
      return { success: false, error: 'No model loaded' };
    }

    try {
      // Check input shape: should be [null, 4, 4, 16] for one-hot encoded board
      const inputShape = this.model.inputs[0].shape;
      if (inputShape.length !== 4 || inputShape[1] !== 4 || inputShape[2] !== 4 || inputShape[3] !== 16) {
        return {
          success: false,
          error: `Invalid input shape: expected [null, 4, 4, 16], got [${inputShape.join(', ')}]`
        };
      }

      // Check outputs: should have policy (4 moves) and value (1 scalar)
      if (this.model.outputs.length < 1) {
        return {
          success: false,
          error: 'Model should have at least 1 output (policy or combined output)'
        };
      }

      console.log(`✅ Model validation passed - Input: [${inputShape.join(', ')}], Outputs: ${this.model.outputs.length}`);
      return { success: true };

    } catch (error) {
      return {
        success: false,
        error: `Model validation error: ${error instanceof Error ? error.message : 'Unknown error'}`
      };
    }
  }

  /**
   * Encode a 2D board array into a one-hot encoded tensor
   *
   * The channel layout must match `encode_board_for_cnn` in
   * training/game_engine.py exactly, or the browser feeds the network an input
   * distribution it was never trained on:
   *
   *   empty cell -> all 16 channels zero
   *   tile 2^p   -> channel p-1 set to 1  (2 -> ch 0, 4 -> ch 1, ... 65536 -> ch 15)
   *
   * @param board - 4x4 array of numbers representing the game board
   * @returns Encoded tensor with shape [1, 4, 4, 16] or null if encoding fails
   */
  public encodeBoard(board: TypeBoard): tf.Tensor4D | null {
    try {
      // Validate input board dimensions
      if (!board || board.length !== 4 || !board.every(row => row.length === 4)) {
        console.error('❌ Invalid board dimensions: expected 4x4 array');
        return null;
      }

      // Build the one-hot volume directly: tf.oneHot has no representation for
      // "no channel set", which is exactly what an empty cell needs.
      const encoded = new Float32Array(4 * 4 * 16);

      for (let row = 0; row < 4; row++) {
        for (let col = 0; col < 4; col++) {
          const cell = board[row][col];
          if (cell <= 0) continue;

          const power = Math.round(Math.log2(cell));
          const channel = power - 1;
          if (channel < 0 || channel >= 16) continue; // outside the trained range

          encoded[(row * 4 + col) * 16 + channel] = 1;
        }
      }

      return tf.tensor4d(encoded, [1, 4, 4, 16]);

    } catch (error) {
      console.error('❌ Error encoding board:', error);
      return null;
    }
  }

  /**
   * Split the model's outputs into policy and value tensors.
   *
   * The training model is functional with outputs ordered [value, policy], but
   * relying on that order makes the frontend silently wrong if the heads are
   * ever reordered. Resolve by output name where available and fall back to the
   * shapes, which are unambiguous (4 units for policy, 1 for value).
   */
  private splitOutputs(
    predictions: tf.Tensor[]
  ): { policyTensor: tf.Tensor; valueTensor: tf.Tensor } {
    const names = this.model?.outputNames ?? [];

    const policyByName = names.findIndex(name => name.includes('policy'));
    const valueByName = names.findIndex(name => name.includes('value'));

    if (policyByName !== -1 && valueByName !== -1 && policyByName !== valueByName) {
      return {
        policyTensor: predictions[policyByName],
        valueTensor: predictions[valueByName]
      };
    }

    const unitsOf = (tensor: tf.Tensor) => tensor.shape[tensor.shape.length - 1];
    const policyByShape = predictions.findIndex(tensor => unitsOf(tensor) === 4);
    const valueByShape = predictions.findIndex(tensor => unitsOf(tensor) === 1);

    if (policyByShape === -1 || valueByShape === -1) {
      throw new Error(
        `Could not identify policy/value outputs from shapes: ${predictions
          .map(tensor => `[${tensor.shape.join(', ')}]`)
          .join(', ')}`
      );
    }

    return {
      policyTensor: predictions[policyByShape],
      valueTensor: predictions[valueByShape]
    };
  }

  /**
   * Predict the best move for a given board state
   * 
   * @param board - 4x4 array representing the current game board
   * @param validMoves - Array of valid move indices (0=up, 1=right, 2=down, 3=left)
   * @returns Promise resolving to prediction with move, confidence, and value
   */
  public async predictMove(board: TypeBoard, validMoves: number[]): Promise<ModelPrediction> {
    // Check if model is ready
    if (!this.isReady() || !this.model) {
      throw new Error('Model not loaded. Call loadModel() first.');
    }

    // Validate inputs
    if (!validMoves || validMoves.length === 0) {
      throw new Error('No valid moves provided');
    }

    if (validMoves.some(move => move < 0 || move > 3)) {
      throw new Error('Invalid move indices. Moves must be 0-3 (up, right, down, left)');
    }

    // Encode the board
    const encodedBoard = this.encodeBoard(board);
    if (!encodedBoard) {
      throw new Error('Failed to encode board');
    }

    const predictions = this.model.predict(encodedBoard) as tf.Tensor | tf.Tensor[];
    const outputs = Array.isArray(predictions) ? predictions : [predictions];

    try {
      let policyTensor: tf.Tensor;
      let valueTensor: tf.Tensor;
      const derived: tf.Tensor[] = [];

      if (outputs.length > 1) {
        ({ policyTensor, valueTensor } = this.splitOutputs(outputs));
      } else {
        // Single fused output: first 4 values = policy, 5th = value
        const flatOutput = tf.reshape(outputs[0], [-1]);
        policyTensor = tf.slice(flatOutput, [0], [4]);
        valueTensor = tf.slice(flatOutput, [4], [1]);
        derived.push(flatOutput, policyTensor, valueTensor);
      }

      // Extract policy and value data
      const [policyData, valueData] = await Promise.all([
        policyTensor.data(),
        valueTensor.data()
      ]);

      derived.forEach(tensor => tensor.dispose());

      const policy = Array.from(policyData);
      const value = valueData[0];

      // The policy head already applies softmax during training, so these are
      // probabilities, not logits. Mask the illegal moves and renormalize -
      // running them through softmax a second time would flatten the
      // distribution and report a confidence near 25% no matter how certain the
      // network actually is.
      const maskedPolicy = policy.map((prob, index) =>
        validMoves.includes(index) ? Math.max(prob, 0) : 0
      );
      const total = maskedPolicy.reduce((sum, prob) => sum + prob, 0);

      // A degenerate policy (everything masked to zero) still has to yield a
      // legal move, so fall back to a uniform choice over the valid ones.
      const normalizedPolicy = total > 0
        ? maskedPolicy.map(prob => prob / total)
        : policy.map((_, index) =>
            validMoves.includes(index) ? 1 / validMoves.length : 0
          );

      // Find the best valid move
      let bestMove = validMoves[0];
      let bestConfidence = normalizedPolicy[bestMove];

      for (const move of validMoves) {
        if (normalizedPolicy[move] > bestConfidence) {
          bestMove = move;
          bestConfidence = normalizedPolicy[move];
        }
      }

      return {
        move: bestMove,
        confidence: bestConfidence,
        value: value,
        policy: normalizedPolicy
      };

    } catch (error) {
      console.error('❌ Error during prediction:', error);
      throw new Error(`Prediction failed: ${error instanceof Error ? error.message : 'Unknown error'}`);
    } finally {
      // Clean up tensors to prevent memory leaks, including on the error path
      encodedBoard.dispose();
      outputs.forEach(tensor => tensor.dispose());
    }
  }

  /**
   * Dispose of the loaded model to free memory
   */
  public dispose(): void {
    if (this.model) {
      this.model.dispose();
      this.model = null;
    }
    this.state = ModelState.UNLOADED;
    this.errorMessage = null;
    console.log('🗑️ AI model disposed');
  }

  /**
   * Get model information for debugging
   */
  public getModelInfo(): object | null {
    if (!this.model) return null;

    return {
      state: this.state,
      inputShape: this.model.inputs[0].shape,
      outputShapes: this.model.outputs.map(output => output.shape),
      parameters: this.model.countParams(),
      backend: tf.getBackend()
    };
  }
}

// Export a singleton instance for use across the application
export const aiModel = new CNN2048Model(); 