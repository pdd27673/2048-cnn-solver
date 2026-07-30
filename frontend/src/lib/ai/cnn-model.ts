import * as tf from '@tensorflow/tfjs';
import { applyMove } from '../game-engine';

// Type definitions
export type TypeBoard = number[][];

/**
 * Defaults mirroring training/trainer.py (CNNTrainer's `gamma` and
 * `reward_scale`). Move selection scores afterstates with
 * `reward / rewardScale + gamma * V`, so these have to match what the model was
 * trained with or the search weighs immediate merges against future value
 * differently than training did.
 *
 * The converter writes the real values into the model's metadata, and
 * loadModel picks them up from there; these are the fallback for a model
 * converted before that was added.
 */
const DEFAULT_GAMMA = 0.99;
const DEFAULT_REWARD_SCALE = 1000;

/**
 * Prefix for static assets, empty unless the app is served from a
 * subdirectory. Next's `basePath` rewrites its own routes and <Image> URLs but
 * not strings we hand to fetch, so a project-site deploy (a GitHub Pages URL
 * like user.github.io/repo) would look for the model at the domain root and
 * 404. Set NEXT_PUBLIC_BASE_PATH to the same value as basePath in
 * next.config.ts for those deploys.
 */
const BASE_PATH = process.env.NEXT_PUBLIC_BASE_PATH ?? '';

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
  private gamma: number = DEFAULT_GAMMA;
  private rewardScale: number = DEFAULT_REWARD_SCALE;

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
   * @param modelPath - Path to the model.json file (default: '<basePath>/model/model.json')
   * @returns Promise resolving to load result with success/error information
   */
  public async loadModel(
    modelPath: string = `${BASE_PATH}/model/model.json`
  ): Promise<ModelLoadResult> {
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

      await this.readTrainingConfig(modelPath);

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
   * Pick up gamma and the reward scale from the converted model's metadata.
   *
   * convert_to_tfjs.py records the values the model was trained with under
   * `userDefinedMetadata` in model.json. tfjs keeps that field private on the
   * loaded model, so read the manifest directly - it is already in the browser
   * cache from loadLayersModel, so this costs nothing. Falling back to the
   * defaults keeps models converted before this was added working.
   */
  private async readTrainingConfig(modelPath: string): Promise<void> {
    this.gamma = DEFAULT_GAMMA;
    this.rewardScale = DEFAULT_REWARD_SCALE;

    try {
      const response = await fetch(modelPath);
      if (!response.ok) return;

      const manifest = (await response.json()) as {
        userDefinedMetadata?: {
          training_config?: { gamma?: number; reward_scale?: number };
        };
      };

      const config = manifest.userDefinedMetadata?.training_config;
      if (!config) return;

      if (typeof config.gamma === 'number' && config.gamma > 0) {
        this.gamma = config.gamma;
      }
      if (typeof config.reward_scale === 'number' && config.reward_scale > 0) {
        this.rewardScale = config.reward_scale;
      }
    } catch {
      // Metadata is an optimisation, not a requirement - keep the defaults.
    }

    console.log(
      `🔧 Move search using gamma=${this.gamma}, rewardScale=${this.rewardScale}`
    );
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
    return this.encodeBoards([board]);
  }

  /**
   * Encode a batch of boards into a [N, 4, 4, 16] tensor.
   *
   * Batched because move selection evaluates every legal afterstate in one
   * forward pass - see predictMove.
   */
  public encodeBoards(boards: TypeBoard[]): tf.Tensor4D | null {
    try {
      const valid = boards.every(
        board => board && board.length === 4 && board.every(row => row.length === 4)
      );
      if (!boards.length || !valid) {
        console.error('❌ Invalid board dimensions: expected 4x4 arrays');
        return null;
      }

      // Build the one-hot volume directly: tf.oneHot has no representation for
      // "no channel set", which is exactly what an empty cell needs.
      const encoded = new Float32Array(boards.length * 4 * 4 * 16);

      boards.forEach((board, index) => {
        const offset = index * 4 * 4 * 16;
        for (let row = 0; row < 4; row++) {
          for (let col = 0; col < 4; col++) {
            const cell = board[row][col];
            if (cell <= 0) continue;

            const power = Math.round(Math.log2(cell));
            const channel = power - 1;
            if (channel < 0 || channel >= 16) continue; // outside the trained range

            encoded[offset + (row * 4 + col) * 16 + channel] = 1;
          }
        }
      });

      return tf.tensor4d(encoded, [boards.length, 4, 4, 16]);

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
   * Predict the best move for a given board state.
   *
   * Uses the same one-ply afterstate lookahead the network was trained to act
   * with: score every legal move by `reward + gamma * V(afterstate)` and take
   * the best. The alternative - reading the policy head directly - is a
   * distilled approximation of exactly this search, and measurably weaker
   * (~17% less score on a checkpoint measured over 60 games, never reaching a
   * tile the lookahead reached). The search costs nothing extra in practice
   * because all four afterstates go through the network in one batched call.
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

    // The afterstate is the board after the slide and merges but before the
    // game drops its random tile - which is exactly what applyMove returns.
    const candidates = validMoves.map(move => ({
      move,
      ...applyMove(board, move)
    }));

    const encodedBoards = this.encodeBoards(candidates.map(c => c.board));
    if (!encodedBoards) {
      throw new Error('Failed to encode board');
    }

    const predictions = this.model.predict(encodedBoards) as tf.Tensor | tf.Tensor[];
    const outputs = Array.isArray(predictions) ? predictions : [predictions];

    try {
      if (outputs.length < 2) {
        throw new Error(
          'Model has no separate value output; cannot score afterstates'
        );
      }

      const { valueTensor } = this.splitOutputs(outputs);
      const values = await valueTensor.data();

      // Same scoring rule as trainer.CNNTrainer.get_action.
      const qValues = candidates.map(
        (candidate, index) =>
          candidate.scoreGained / this.rewardScale + this.gamma * values[index]
      );

      let bestIndex = 0;
      for (let index = 1; index < qValues.length; index++) {
        if (qValues[index] > qValues[bestIndex]) bestIndex = index;
      }

      // Softmax over the move values, purely so the analysis panel has a
      // readable distribution. The temperature is a display choice - it does
      // not affect which move is played.
      const temperature = 0.1;
      const maxQ = qValues[bestIndex];
      const weights = qValues.map(q => Math.exp((q - maxQ) / temperature));
      const total = weights.reduce((sum, weight) => sum + weight, 0);

      const policy = [0, 0, 0, 0];
      candidates.forEach((candidate, index) => {
        policy[candidate.move] = total > 0 ? weights[index] / total : 0;
      });

      return {
        move: candidates[bestIndex].move,
        confidence: policy[candidates[bestIndex].move],
        value: maxQ,
        policy
      };

    } catch (error) {
      console.error('❌ Error during prediction:', error);
      throw new Error(`Prediction failed: ${error instanceof Error ? error.message : 'Unknown error'}`);
    } finally {
      // Clean up tensors to prevent memory leaks, including on the error path
      encodedBoards.dispose();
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