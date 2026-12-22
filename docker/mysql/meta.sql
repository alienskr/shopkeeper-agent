SET NAMES utf8mb4;
CREATE DATABASE meta DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci;
GRANT ALL PRIVILEGES ON meta.* TO 'didilili'@'%';

USE meta;

DROP TABLE IF EXISTS table_info;
CREATE TABLE table_info
(
    id          VARCHAR(64) PRIMARY KEY COMMENT '表编号',
    name        VARCHAR(128) NOT NULL COMMENT '表名称',
    role        VARCHAR(32) NOT NULL COMMENT '表类型(fact/dim)',
    domain      VARCHAR(32) NOT NULL COMMENT '业务域(交易域/商品域/用户域/公共域)',
    description TEXT NOT NULL COMMENT '表描述',
    priority    INT NOT NULL DEFAULT 0 COMMENT '热点优先级，越大越优先'
);



DROP TABLE IF EXISTS column_info;
CREATE TABLE column_info
(
    id          VARCHAR(64) PRIMARY KEY COMMENT '列编号',
    name        VARCHAR(128) NOT NULL COMMENT '列名称',
    type        VARCHAR(64) NOT NULL COMMENT '数据类型',
    role        VARCHAR(32) NOT NULL COMMENT '列类型(primary_key,foreign_key,measure,dimension)',
    examples    JSON NOT NULL COMMENT '数据示例',
    description TEXT NOT NULL COMMENT '列描述',
    alias       JSON NOT NULL COMMENT '列别名',
    table_id    VARCHAR(64) NOT NULL COMMENT '所属表编号'
);

DROP TABLE IF EXISTS metric_info;
CREATE TABLE metric_info
(
    id               VARCHAR(64) PRIMARY KEY COMMENT '指标编码',
    name             VARCHAR(128) NOT NULL COMMENT '指标名称',
    description      TEXT NOT NULL COMMENT '指标描述',
    relevant_columns JSON NOT NULL COMMENT '关联的列',
    alias            JSON NOT NULL COMMENT '指标别名',
    domain           VARCHAR(32) NOT NULL COMMENT '业务域(交易域/商品域/用户域/公共域)',
    type             VARCHAR(32) COMMENT '聚合方式(sum/avg/count/count_distinct)',
    expr             VARCHAR(128) COMMENT '聚合表达式',
    filters          JSON COMMENT '固定过滤条件'
);


DROP TABLE IF EXISTS column_metric;
CREATE TABLE column_metric
(
    column_id VARCHAR(64) COMMENT '列编号',
    metric_id VARCHAR(64) COMMENT '指标编号',
    PRIMARY KEY (column_id, metric_id)
);


DROP TABLE IF EXISTS build_state;
CREATE TABLE build_state
(
    config_path VARCHAR(255) PRIMARY KEY COMMENT '配置文件路径',
    config_hash VARCHAR(64) NOT NULL COMMENT '配置文件内容的 sha256',
    built_at    DATETIME     NOT NULL COMMENT '最近一次构建完成时间',
    status      VARCHAR(32)  NOT NULL COMMENT 'SUCCESS / FAILED'
);
