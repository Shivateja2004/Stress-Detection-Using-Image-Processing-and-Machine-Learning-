import { useRef, useState } from "react";
import Webcam from "react-webcam";

export default function Home() {

  const webcamRef = useRef(null);

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const capture = async () => {

    const imageSrc = webcamRef.current.getScreenshot();

    if (!imageSrc) return;

    setLoading(true);

    try {
      const res = await fetch("https://your-backend-url/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json"
        },
        body: JSON.stringify({ image: imageSrc })
      });

      const data = await res.json();
      setResult(data);

    } catch (err) {
      console.error(err);
    }

    setLoading(false);
  };

  return (
    <div className="container">

      <h1>🧠 Stress & Mood Detection</h1>

      <Webcam
        ref={webcamRef}
        screenshotFormat="image/jpeg"
        width={350}
      />

      <button onClick={capture}>
        Capture & Analyze
      </button>

      {loading && <p>Processing...</p>}

      {result && (
        <div className="result">
          <h2>Mood: {result.emotion}</h2>
          <h3>Stress: {result.stress}%</h3>
          <h3>Confidence: {result.confidence}%</h3>
        </div>
      )}

    </div>
  );
}