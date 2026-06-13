from enum import Enum

class ResponseSignal(Enum):

    FILE_VALIDATED_SUCCESS="file validate sucess"
    FILE_TYPE_NOT_SUPPORTED="file type not supported"
    FILE_SIZE_EXCEEDED="file size exceeded"
    FILE_UPLOADE_SUCESS="file uploaded success"
    FILE_UPLOADE_FAILED="file uploaded failed"
    FILE_SAVED_DONE="saved file in wanted path"