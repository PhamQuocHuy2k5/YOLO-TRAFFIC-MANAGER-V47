USE yolo_traffic;
GO

-- Nâng cấp database V2/V3/V4/V5 lên V6 mà không xóa dữ liệu cũ.
IF OBJECT_ID('dbo.traffic_events', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.traffic_events (
        id INT IDENTITY(1,1) PRIMARY KEY,
        detection_id INT NOT NULL,
        track_id INT NULL,
        class_name NVARCHAR(50) NOT NULL,
        direction NVARCHAR(20) NULL,
        frame_index INT NULL,
        confidence DECIMAL(7,6) NOT NULL CONSTRAINT DF_traffic_events_conf DEFAULT 0,
        created_at DATETIME2 NOT NULL CONSTRAINT DF_traffic_events_created DEFAULT SYSDATETIME(),
        CONSTRAINT FK_traffic_events_detections
            FOREIGN KEY (detection_id) REFERENCES dbo.detections(id) ON DELETE CASCADE
    );
END;
GO

SELECT TOP 20 * FROM dbo.traffic_events ORDER BY id DESC;
GO
