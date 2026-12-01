USE yolo_traffic;
GO

IF OBJECT_ID('dbo.license_plate_events', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.license_plate_events (
        id INT IDENTITY(1,1) PRIMARY KEY,
        detection_id INT NOT NULL,
        track_id INT NULL,
        vehicle_type NVARCHAR(50) NULL,
        plate_text NVARCHAR(30) NOT NULL,
        plate_color NVARCHAR(30) NULL,
        plate_category NVARCHAR(200) NULL,
        plate_confidence DECIMAL(7,6) NOT NULL DEFAULT 0,
        ocr_confidence DECIMAL(7,6) NOT NULL DEFAULT 0,
        created_at DATETIME2 NOT NULL DEFAULT SYSDATETIME(),
        CONSTRAINT FK_plate_events_detections
            FOREIGN KEY (detection_id) REFERENCES dbo.detections(id) ON DELETE CASCADE
    );
END;
GO

SELECT TOP 50 * FROM dbo.license_plate_events ORDER BY id DESC;
GO
