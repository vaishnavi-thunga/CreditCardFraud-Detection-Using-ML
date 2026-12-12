from django.urls import path
from . import views
from . import analytics


urlpatterns = [

    path(
        'upload/',
        views.upload_dataset,
        name='upload_dataset'
    ),

    path(
        'datasets/',
        views.dataset_history,
        name='dataset_history'
    ),

    path(
        'predict/',
        views.fraud_prediction,
        name='fraud_prediction'
    ),

    path(
        'prediction/<int:prediction_id>/',
        views.prediction_result,
        name='prediction_result'
    ),

    path(
        'hmm-predict/',
        views.hmm_prediction_view,
        name='hmm_prediction'
    ),

    path(
        'autoencoder-predict/',
        views.autoencoder_prediction_view,
        name='autoencoder_prediction'
    ),

    path(
        'bulk-predict/<int:dataset_id>/',
        views.bulk_prediction_view,
        name='bulk_prediction'
    ),

    path(
        'bulk-results/<int:dataset_id>/',
        views.bulk_results,
        name='bulk_results'
    ),

    path(
        'download-result/<int:result_id>/',
        views.download_bulk_result,
        name='download_bulk_result'
    ),

    path(
        'transaction-history/',
        views.transaction_history,
        name='transaction_history'
    ),

    # Phase 11 - Fraud Analytics

    path(
        'analytics/',
        analytics.fraud_analytics,
        name='fraud_analytics'
    ),

]