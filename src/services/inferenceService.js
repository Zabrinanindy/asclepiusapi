const tf = require('@tensorflow/tfjs');
const jpeg = require('jpeg-js');
const InputError = require('../exceptions/InputError');

async function predictClassification(model, image) {
    try {
        const decoded = jpeg.decode(image, { useTArray: true, formatAsRGBA: false });
        const rawImage = tf.tensor3d(decoded.data, [decoded.height, decoded.width, 3]);
        const resized = tf.image.resizeNearestNeighbor(rawImage, [224, 224]);
        const tensor = resized.expandDims().toFloat();
        rawImage.dispose();
        resized.dispose();

        const prediction = model.predict(tensor);
        const score = await prediction.data();
        const resultScore = Math.max(...score) * 100;
        const result = resultScore > 50 ? 'Cancer' : 'Non-cancer';

        const suggestion =
            result === 'Cancer' ? 'Periksa diri anda ke dokter!' : 'Kanker tidak terdeteksi.';

        tensor.dispose();
        prediction.dispose();

        return { confidenceScore: resultScore, result, suggestion };
    } catch (error) {
        console.error("Prediction Error:", error.message || error);

        if (error instanceof InputError) {
            throw error;
        }
        throw new InputError('Terjadi kesalahan dalam melakukan prediksi');
    }
}

module.exports = predictClassification;