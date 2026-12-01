/*
    VISION TRAFFIC AI
    Microsoft SQL Server / SSMS
    Chạy toàn bộ file này bằng nút Execute.
*/

USE master;
GO

IF DB_ID(N'yolo_traffic') IS NULL
BEGIN
    CREATE DATABASE yolo_traffic;
END;
GO

USE yolo_traffic;
GO

IF OBJECT_ID(N'dbo.detections', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.detections
    (
        id INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
        source_name NVARCHAR(255) NOT NULL,
        source_type NVARCHAR(20) NOT NULL,
        output_path NVARCHAR(1000) NULL,
        created_at DATETIME2 NOT NULL
            CONSTRAINT DF_detections_created_at DEFAULT SYSDATETIME()
    );
END;
GO

IF OBJECT_ID(N'dbo.detection_details', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.detection_details
    (
        id INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
        detection_id INT NOT NULL,
        class_name NVARCHAR(100) NOT NULL,
        quantity INT NOT NULL
            CONSTRAINT DF_detection_details_quantity DEFAULT 0,
        avg_confidence DECIMAL(7,6) NOT NULL
            CONSTRAINT DF_detection_details_conf DEFAULT 0,

        CONSTRAINT FK_detection_details_detections
            FOREIGN KEY (detection_id)
            REFERENCES dbo.detections(id)
            ON DELETE CASCADE
    );
END;
GO

IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = N'IX_detections_created_at'
      AND object_id = OBJECT_ID(N'dbo.detections')
)
BEGIN
    CREATE INDEX IX_detections_created_at
    ON dbo.detections(created_at);
END;
GO

IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = N'IX_detection_details_class_name'
      AND object_id = OBJECT_ID(N'dbo.detection_details')
)
BEGIN
    CREATE INDEX IX_detection_details_class_name
    ON dbo.detection_details(class_name);
END;
GO

SELECT DB_NAME() AS CurrentDatabase;
SELECT name FROM sys.tables ORDER BY name;
GO


-- V6: sự kiện xe vượt qua vạch đếm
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
