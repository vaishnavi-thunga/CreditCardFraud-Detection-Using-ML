from django.contrib import admin

from .models import (
    Dataset,
    Prediction,
    BulkPrediction
)


@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):

    list_display = (

        'name',

        'user',

        'dataset_type',

        'has_labels',

        'total_transactions',

        'uploaded_at'

    )

    search_fields = (
        'name',
        'user__username'
    )

    list_filter = (
        'dataset_type',
        'has_labels',
        'uploaded_at'
    )


@admin.register(Prediction)
class PredictionAdmin(admin.ModelAdmin):

    list_display = (

        'user',

        'amount',

        'algorithm',

        'prediction',

        'fraud_probability',

        'created_at'

    )

    list_filter = (

        'algorithm',

        'prediction',

        'created_at'

    )

    search_fields = ('user__username',)


@admin.register(BulkPrediction)
class BulkPredictionAdmin(admin.ModelAdmin):

    list_display = (

        'user',

        'dataset',

        'algorithm',

        'total_transactions',

        'genuine_transactions',

        'fraud_transactions',

        'fraud_rate',

        'created_at'

    )

    list_filter = (

        'algorithm',

        'created_at'

    )

    search_fields = (

        'user__username',

        'dataset__name'

    )