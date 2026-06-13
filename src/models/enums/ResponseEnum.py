from enum import Enum

class ResponseSignal(Enum):

    FILE_VALIDATED_SUCCESS="file validate sucess"
    FILE_TYPE_NOT_SUPPORTED="file type not supported"
    FILE_SIZE_EXCEEDED="file size exceeded"
    FILE_UPLOADE_SUCESS="file uploaded success"
    FILE_UPLOADE_FAILED="file uploaded failed"
    FILE_SAVED_DONE="saved file in wanted path"
    PROCESSING_SUCCESS = "processing_success"
    PROCESSING_FAILED = "processing_failed"
    NO_FILES_ERROR = "not_found_files"
    FILE_ID_ERROR = "no_file_found_with_this_id"
    PROJECT_NOT_FOUND_ERROR = "project_not_found"
    INSERT_INTO_VECTORDB_ERROR = "insert_into_vectordb_error"
    INSERT_INTO_VECTORDB_SUCCESS = "insert_into_vectordb_success"
    VECTORDB_COLLECTION_RETRIEVED = "vectordb_collection_retrieved"
    VECTORDB_SEARCH_ERROR = "vectordb_search_error"
    VECTORDB_SEARCH_SUCCESS = "vectordb_search_success"
    RAG_ANSWER_ERROR = "rag_answer_error"
    RAG_ANSWER_SUCCESS = "rag_answer_success"
    DATA_PUSH_TASK_READY="data_push_task_ready"
    PROCESS_AND_PUSH_WORKFLOW_READY="process_and_push_workflow_ready"