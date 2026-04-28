const fs = require('fs');

async function test() {
  // Read your outfit image
  const imagePath = 'C:\\Users\\timbu\\Downloads\\outfit.jpg';
  const imageBuffer = fs.readFileSync(imagePath);
  const imageBase64 = imageBuffer.toString('base64');

  const body = {
    imageBase64: imageBase64
  };

  const response = await fetch('http://localhost:3000/score', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body)
  });

  const result = await response.json();
  console.log('Server response:', result);
}

test().catch(console.error);