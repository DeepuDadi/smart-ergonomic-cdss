#include <Wire.h>
#include <MPU6050.h>
#include <WiFi.h>
#include <WebSocketsClient.h>
#include <Adafruit_BusIO_Register.h>

const char *ssid = "Deepika’s iPhone";
const char *password = "saanvika";

// Replace with your WebSocket server address
const char *webSocketServer = "172.20.10.3";
const int webSocketPort = 8000;
const char *webSocketPath = "/";

MPU6050 mpu; 
WebSocketsClient client;

bool wifiConnected = false;

void setup()
{
  Serial.begin(9600);
  Wire.begin();
  mpu.initialize();

 
  if (!mpu.testConnection()) {
    Serial.println("MPU6050 connection failed!");
    while(1); // Stop if sensor is missing
  }


  mpu.setFullScaleAccelRange(MPU6050_ACCEL_FS_8); 


  mpu.setFullScaleGyroRange(MPU6050_GYRO_FS_2000);

 
  mpu.setDLPFMode(MPU6050_DLPF_BW_42); 


  // Connect to Wi-Fi
  WiFi.begin(ssid, password);
  while (WiFi.status() != WL_CONNECTED)
  {
    delay(500);
    Serial.print(".");
  }
  Serial.println("");
  Serial.print("Connected to WiFi network with IP Address: ");
  Serial.println(WiFi.localIP());
  client.begin(webSocketServer, webSocketPort, "/ws");
  Serial.println(client.isConnected());
  wifiConnected = true;
}

void loop()
{
  if (wifiConnected)
  {
    client.loop();

    // Get sensor data
    int16_t ax, ay, az;
    int16_t gx, gy, gz;
    mpu.getAcceleration(&ax, &ay, &az);
    mpu.getRotation(&gx, &gy, &gz);

   
    String payload = "{\"acceleration_x\":" + String(ax) +
                     ",\"acceleration_y\":" + String(ay) +
                     ",\"acceleration_z\":" + String(az) +
                     ",\"gyro_x\":" + String(gx) +   // Changed name to match Python code
                     ",\"gyro_y\":" + String(gy) +
                     ",\"gyro_z\":" + String(gz) + "}";

    
    client.sendTXT(payload);
    
 
    delay(25); 
  }
}
