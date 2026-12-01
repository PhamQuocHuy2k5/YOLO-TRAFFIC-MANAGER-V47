USE yolo_traffic;
GO

SELECT TOP 100 *
FROM dbo.detections
ORDER BY id DESC;
GO

SELECT TOP 200 *
FROM dbo.detection_details
ORDER BY id DESC;
GO

SELECT
    class_name,
    SUM(quantity) AS total_quantity,
    CAST(AVG(CAST(avg_confidence AS FLOAT)) AS DECIMAL(7,4)) AS avg_confidence
FROM dbo.detection_details
GROUP BY class_name
ORDER BY total_quantity DESC;
GO

SELECT TOP 20 * FROM dbo.traffic_events ORDER BY id DESC;
